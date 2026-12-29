// SPDX-License-Identifier: GPL-3.0-or-later
//! Meshes the backend's GPU transforms, in the quick mode: which draws and
//! which of their triangles it may take, and what its vertex programs need to
//! know (shaders/mesh.cg).
//!
//! The programs put a vertex where `gesimd::Place` does, but they see one
//! vertex and never a triangle. A triangle the GE cuts at the near plane or
//! leaves out for one corner stays with ge.rs, so a part of a mesh goes to the
//! GPU only if the box around it keeps clear of those planes.

use core::simd::{cmp::{SimdPartialOrd, SimdOrd}, num::{SimdInt, SimdUint, SimdFloat}, Select, f32x4, i16x4, u16x8, u8x8, Mask};
use nativeres_core::{ge_state::GeState, vertex::{VertexFormat, VertexLayout}};
use crate::{gelight::Lights, gesimd, prof::Fallback, Vertex, DEPTHS};

/// What a backend draws a mesh from, as `GeMesh` in the C interface.
#[repr(C)]
pub struct Mesh {
    pub vertices: *const u8, pub bytes: u32, pub stride: u32, pub format: u32,
    pub position: u32, pub texcoord: u32, pub color: u32, pub normal: u32, pub weights: u32,
    pub lights: u32, pub bones: u32, pub texgen: u32, pub cull: u32,
    pub uniforms: *const [f32; 4], pub vectors: u32,
    /// Names the vertices and the triangles, 0 for nothing.
    pub serial: u32,
    /// Of a mesh the backend holds: which corner to begin with.
    pub first: u32,
}
impl Mesh {
    /// Whether each of these vertices has an opaque colour of its own.
    pub fn opaque_colors(f: VertexFormat, layout: &VertexLayout, vertices: &[u8]) -> bool {
        layout.color_offset.is_some_and(|at| match f.0 >> 2 & 7 {
            4 => true,
            kind => {
                let mask = match kind { 5 => 0x80, 6 => 0xf0, _ => 0xff };
                let last = at as usize + if kind == 7 { 3 } else { 1 };
                vertices.get(last..).is_some_and(|bytes| bytes.iter().step_by(layout.size as usize).all(|alpha| alpha & mask == mask))
            }
        })
    }
    /// Whether all of its vertices leave the vertex program opaque; `colors`
    /// says it of their own.
    pub fn opaque(&self, colors: impl Fn() -> bool) -> bool {
        // (`describe` has filled in what the lights' part of them needs.)
        let u = |i: usize| unsafe { *self.uniforms.add(i) };
        let material = || self.color == NOWHERE && u(9)[3] == 255.0;
        if self.lights == 0 { return colors() || material() }
        u(23)[3] == 511.0 && if u(27)[0] > 0.5 { colors() || material() } else { u(24)[3] == 511.0 }
    }
}
/// The offset of a part a format has not.
const NOWHERE: u32 = 0xffff_ffff;

/// One PRIM of those drawn together: they differ in nothing but this.
#[derive(Clone, Copy)]
pub struct Piece { pub prim: u32, pub count: u32, pub vertices: u32, pub indices: u32 }
impl Piece {
    pub const MOST: usize = 256;
    pub const NONE: Self = Self { prim: 0, count: 0, vertices: 0, indices: 0 };
    /// The triangles of a part of one that is checked by itself.
    const PART: u32 = 32;
    pub fn triangles(&self) -> u32 { if self.prim == 3 { self.count/3 } else { self.count.saturating_sub(2) } }
    /// The part from this triangle on, as a draw of its own, and how many it
    /// has. A strip's starts at an even one, which keeps the way it faces.
    pub fn part(&self, from: u32, index_size: u32, stride: u32) -> (Piece, u32) {
        if self.prim == 5 { return (*self, self.triangles()) }
        let n = (self.triangles() - from).min(Self::PART);
        let (first, count) = if self.prim == 3 { (3*from, 3*n) } else { (from, n + 2) };
        let mut part = Piece { count, ..*self };
        if index_size == 0 { part.vertices = part.vertices.wrapping_add(first*stride); }
            else { part.indices = part.indices.wrapping_add(first*index_size); }
        (part, n)
    }
    /// The places of a triangle's corners, in the order that has it face as
    /// the GE sees it.
    #[inline(always)]
    pub fn corners(prim: u32, i: u32) -> [u32; 3] {
        match prim { 3 => [3*i, 3*i + 1, 3*i + 2], 5 => [0, i + 1, i + 2], _ => [i + (i & 1), i + 1 - (i & 1), i + 2] }
    }
}

/// A part of a mesh: which of the vertices read are its own, the first of them
/// being number `low` of its PRIM, and where its indices start. One with no
/// vertices could not be read here.
#[derive(Clone, Copy)]
pub struct Part { pub piece: Piece, pub triangles: u32, pub first: u32, pub vertices: u32, pub indices: u32, pub low: u32,
    /// Around its vertices as they are, and as the bones move them.
    pub local: Bounds, pub bounds: Bounds,
    /// Those bones, a bit each.
    pub bones: u8, pub verdict: Verdict }

impl Part {
    pub const MOST: usize = 384;
    pub const NONE: Self = Self { piece: Piece::NONE, triangles: 0, first: 0, vertices: 0, indices: 0, low: 0, local: Bounds::EMPTY, bounds: Bounds::EMPTY, bones: 0, verdict: Verdict::Unsure };
}

/// The smallest box around some positions; empty with `low` above `high`.
#[derive(Clone, Copy, PartialEq)]
pub struct Bounds { low: [f32; 3], high: [f32; 3] }
impl Bounds {
    pub const EMPTY: Self = Self { low: [f32::MAX; 3], high: [f32::MIN; 3] };
    pub fn join(&self, other: &Bounds) -> Bounds {
        Bounds { low: core::array::from_fn(|k| self.low[k].min(other.low[k])), high: core::array::from_fn(|k| self.high[k].max(other.high[k])) }
    }
    /// The one around `n` vertices, `None` if a position is no number. There
    /// are 16 bytes to read from the start of every position.
    pub fn of(f: VertexFormat, at: *const u8, stride: usize, n: usize) -> Option<Self> {
        let scale = f32x4::splat(f.position_scale());
        let (low, high) = match f.0 >> 7 & 3 {
            3 => {
                let read = |i: usize| unsafe { at.add(i*stride).cast::<f32x4>().read_unaligned() };
                let (mut low, mut high, mut odd) = (f32x4::splat(f32::MAX), f32x4::splat(f32::MIN), f32x4::splat(0.0));
                for i in 0..n {
                    let v = read(i);
                    low = v.simd_lt(low).select(v, low);
                    high = v.simd_gt(high).select(v, high);
                    odd += v - v;
                }
                let odd = odd.to_array();
                if odd[0] + odd[1] + odd[2] != 0.0 { return None }
                (low, high)
            }
            2 => {
                let read = |i: usize| unsafe { at.add(i*stride).cast::<i16x4>().read_unaligned() };
                let (mut low, mut high) = (i16x4::splat(i16::MAX), i16x4::splat(i16::MIN));
                for i in 0..n { let v = read(i); (low, high) = (low.simd_min(v), high.simd_max(v)); }
                (low.cast::<f32>()*scale, high.cast::<f32>()*scale)
            }
            _ => {
                let read = |i: usize| unsafe { let p = at.add(i*stride).cast::<i8>(); [0, 1, 2].map(|k| i16::from(*p.add(k))) };
                let (mut low, mut high) = (i16x4::splat(i16::MAX), i16x4::splat(i16::MIN));
                for i in 0..n {
                    let [x, y, z] = read(i);
                    let v = i16x4::from_array([x, y, z, 0]);
                    (low, high) = (low.simd_min(v), high.simd_max(v));
                }
                (low.cast::<f32>()*scale, high.cast::<f32>()*scale)
            }
        };
        let three = |v: f32x4| { let v = v.to_array(); [v[0], v[1], v[2]] };
        Some(Self { low: three(low), high: three(high) })
    }
    /// The one around everything the bones may make of this one, `weights`
    /// being the largest each has and `sum` the least and the most they add
    /// up to.
    fn moved(&self, bones: &[f32; 96], weights: &[f32], sum: [f32; 2]) -> Option<Bounds> {
        let mut out = Bounds::EMPTY;
        for (bone, &weight) in bones.as_chunks::<12>().0.iter().zip(weights) {
            if weight == 0.0 { continue }
            if !bone.iter().all(|v| v.is_finite()) { return None }
            for row in 0..3 {
                let (mut low, mut high) = (bone[9 + row], bone[9 + row]);
                for k in 0..3 {
                    let (a, b) = (bone[3*k + row]*self.low[k], bone[3*k + row]*self.high[k]);
                    low += a.min(b);
                    high += a.max(b);
                }
                out.low[row] = out.low[row].min(low);
                out.high[row] = out.high[row].max(high);
            }
        }
        if sum[1] == 0.0 { return Some(Bounds { low: [0.0; 3], high: [0.0; 3] }) }
        // A little more for what each step rounds.
        for row in 0..3 {
            let (low, high) = (out.low[row], out.high[row]);
            let spare = (low.abs().max(high.abs()))*sum[1]*(1.0/65536.0);
            out.low[row] = (low*sum[0]).min(low*sum[1]) - spare;
            out.high[row] = (high*sum[0]).max(high*sum[1]) + spare;
        }
        Some(out)
    }
    /// What bones make of it, `weights` being those of its vertices.
    pub fn skinned(&self, bones: &[f32; 96], &(most, sum): &([f32; 8], [f32; 2])) -> Option<Bounds> {
        let out = self.moved(bones, &most, sum)?;
        (0..3).all(|k| out.low[k].is_finite() && out.high[k].is_finite()).then_some(out)
    }
    /// The largest weight of each bone among `n` vertices, and the least and
    /// the most that a vertex's add up to.
    pub fn weights(f: VertexFormat, at: *const u8, stride: usize, n: usize) -> Option<([f32; 8], [f32; 2])> {
        let (count, scale) = (f.weight_count() as usize, f.weight_scale());
        let (mut most, mut sum) = ([0.0f32; 8], [f32::MAX, 0.0f32]);
        if f.0 >> 9 & 3 != 3 {
            // Whole numbers, all of a vertex at once. There are 16 bytes to
            // read here too.
            let bytes = f.0 >> 9 & 3 == 1;
            let kept = Mask::<i16, 8>::from_bitmask((1 << count) - 1);
            let (mut top, mut least, mut largest) = (u16x8::splat(0), u32::MAX, 0);
            for i in 0..n {
                let p = unsafe { at.add(i*stride) };
                let w = if bytes { unsafe { p.cast::<u8x8>().read_unaligned() }.cast::<u16>() } else { unsafe { p.cast::<u16x8>().read_unaligned() } };
                let w = kept.select(w, u16x8::splat(0));
                top = top.simd_max(w);
                let total = if count == 1 { u32::from(w[0]) } else {
                    let w = w.to_array();
                    w.into_iter().map(u32::from).sum()
                };
                (least, largest) = (least.min(total), largest.max(total));
            }
            most = top.to_array().map(|w| f32::from(w)*scale);
            sum = [least as f32*scale, largest as f32*scale];
        } else {
            for i in 0..n {
                let mut total = 0.0;
                for (k, most) in most[..count].iter_mut().enumerate() {
                    let w = unsafe { at.add(i*stride + 4*k).cast::<f32>().read_unaligned() }*scale;
                    if !(w >= 0.0 && w <= 65536.0) { return None }
                    *most = most.max(w);
                    total += w;
                }
                sum = [sum[0].min(total), sum[1].max(total)];
            }
        }
        Some((most, sum))
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Verdict {
    /// The GE draws nothing of it.
    Outside,
    /// The GE may cut a triangle of it, or leave one out.
    Unsure,
    /// Every triangle is drawn as it is, within these pixels: left, top,
    /// right and bottom.
    Inside([f32; 4]),
}

/// Where a draw's positions fall.
pub struct View {
    columns: [f32x4; 4], sizes: [f32x4; 4],
    /// How far past the four planes at the sides a place is, by columns, and
    /// then past the far and the near one, and behind w = 0.
    planes: [[f32x4; 4]; 2],
    /// Which of these cut: all bits or none.
    cuts: [Mask<i32, 4>; 2],
    scale: [f32; 3], centre: [f32; 3], off: [f32; 2],
    near: bool, depth: [f32; 2], scissor: [f32; 4],
    /// The planes (`Corner::outside`) with pixels of the draw past them: the
    /// GE drops a triangle that is past one, pixels or not.
    seen: u32,
    /// The GE has a rule of its own for triangles taller than this.
    tall: f32,
}
impl View {
    /// `m`: world, view and projection matrix in one. `off`: what comes off x
    /// and y, in pixels. `near`: whether the near plane cuts. `depth`: the
    /// range of depths that is drawn. `scissor`: past its last pixel.
    pub fn of(m: &[f32; 16], scale: [f32; 3], centre: [f32; 3], off: [f32; 2], near: bool, depth: [f32; 2], scissor: [f32; 4], tall: f32) -> Self {
        let columns: [f32x4; 4] = core::array::from_fn(|k| f32x4::from_slice(&m[4*k..4*k + 4]));
        let seen = (0..4).fold(0, |seen, plane| {
            let (axis, way) = (plane/2, if plane & 1 == 0 { scale[plane/2] } else { -scale[plane/2] });
            let edge = centre[axis] + way - off[axis];
            let hidden = if way > 0.0 { edge > scissor[2 + axis] - 0.25 } else { edge < scissor[axis] + 0.25 };
            seen | (!hidden as u32) << plane
        });
        // Nothing hides what is past the far plane.
        let seen = seen | 16;
        let planes = [columns.map(|c| { let [x, y, _, w] = c.to_array(); f32x4::from_array([x - w, -x - w, y - w, -y - w]) }),
            columns.map(|c| { let [_, _, z, w] = c.to_array(); f32x4::from_array([z - w, -z - w, -w, 0.0]) })];
        let cuts = [Mask::from_array([0, 1, 2, 3].map(|plane| seen >> plane & 1 != 0)), Mask::from_array([true, near, true, false])];
        Self { seen, sizes: columns.map(|c| c.abs()), columns, planes, cuts, scale, centre, off, near, depth, scissor, tall }
    }
    pub fn verdict(&self, b: &Bounds) -> Verdict {
        self.checked(b).unwrap_or(Verdict::Unsure)
    }
    pub(crate) fn checked(&self, b: &Bounds) -> Result<Verdict, Fallback> {
        // How far the GE's arithmetic, with 16 bits, may be from this.
        let mut size = self.sizes[3];
        for k in 0..3 { size += self.sizes[k]*f32x4::splat(b.low[k].abs().max(b.high[k].abs())); }
        let [ex, ey, ez, ew] = (size*f32x4::splat(1.0/8192.0)).to_array();
        // (Numbers this large leave a float on the way.)
        if !size.simd_lt(f32x4::splat(1e18)).all() { return Err(Fallback::NumericBounds) }
        // The furthest and the least far past each plane that a corner is.
        let splat = f32x4::splat;
        let middle: [f32; 3] = core::array::from_fn(|k| (b.low[k] + b.high[k])*0.5);
        let half: [f32; 3] = core::array::from_fn(|k| (b.high[k] - b.low[k])*0.5);
        let past = self.planes.map(|p| {
            let at = p[0]*splat(middle[0]) + p[1]*splat(middle[1]) + p[2]*splat(middle[2]) + p[3];
            let around = p[0].abs()*splat(half[0]) + p[1].abs()*splat(half[1]) + p[2].abs()*splat(half[2]);
            [at - around, at + around]
        });
        let sides = f32x4::from_array([ex + ew, ex + ew, ey + ew, ey + ew]);
        let ends = f32x4::from_array([ez + ew, ez + ew, 2.0*ew + 1e-12, f32::MAX]);
        if (past[0][0].simd_gt(sides) | past[1][0].simd_gt(ends) & Mask::from_array([true, true, false, false])).any() { return Ok(Verdict::Outside) }
        let cut = [!past[0][1].simd_lt(-sides) & self.cuts[0], !past[1][1].simd_lt(-ends) & self.cuts[1]];
        if (cut[0] | cut[1]).any() {
            let [far, near, w, _] = cut[1].to_array();
            return Err(if w { Fallback::ClipW } else if near { Fallback::NearPlane } else if far { Fallback::FarPlane } else { Fallback::SideClipPlane })
        }
        // The box's corners four at a time, those with the least z and those
        // with the most.
        let flat: [[f32x4; 2]; 4] = core::array::from_fn(|row| {
            let at = |k: usize| self.columns[k].to_array()[row];
            let (x, y, z) = ([at(0)*b.low[0], at(0)*b.high[0]], [at(1)*b.low[1], at(1)*b.high[1]], [at(2)*b.low[2], at(2)*b.high[2]]);
            let face = splat(at(3)) + f32x4::from_array([x[0], x[1], x[0], x[1]]) + f32x4::from_array([y[0], y[0], y[1], y[1]]);
            [face + splat(z[0]), face + splat(z[1])]
        });
        let [xs, ys, zs, ws] = flat;
        let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
        let over = ws.map(|w| splat(1.0)/w);
        for (k, (c, e)) in [(xs, ex), (ys, ey), (zs, ez)].into_iter().enumerate() {
            for half in 0..2 {
                let at = c[half]*over[half];
                let spare = (splat(e) + at.abs()*splat(ew))*over[half]*splat(self.scale[k].abs()*2.0);
                let at = at*splat(self.scale[k]) + splat(self.centre[k]);
                low[k] = low[k].min((at - spare).reduce_min());
                high[k] = high[k].max((at + spare).reduce_max());
            }
        }
        if !(low[0] > 2.0 && low[1] > 2.0 && high[0] < 4093.0 && high[1] < 4093.0) { return Err(Fallback::Screen) }
        if !(high[1] - low[1] < self.tall) { return Err(Fallback::Tall) }
        if !(low[2] > self.depth[0] && high[2] < self.depth[1]) { return Err(Fallback::Depth) }
        let at = [low[0] - self.off[0] - 1.0, low[1] - self.off[1] - 1.0, high[0] - self.off[0] + 1.0, high[1] - self.off[1] + 1.0];
        let [left, top, right, bottom] = self.scissor;
        if at[0] >= right || at[1] >= bottom || at[2] <= left || at[3] <= top { return Ok(Verdict::Outside) }
        Ok(Verdict::Inside(at))
    }
    pub(crate) fn scissor(&self) -> [f32; 4] { self.scissor }
    pub(crate) fn tall(&self) -> f32 { self.tall }
    /// Classifies `n` untransformed vertices for per-triangle frustum culling
    /// and GPU admission. `at` points to vertex 0's position field with 16
    /// readable bytes from each position (as `Packing::ROOM` guarantees).
    /// `skin` moves those with weights. Returns `(all_past_mask, all_safe)`.
    pub(crate) fn classify_vertices(&self, f: VertexFormat, at: *const u8, stride: usize, n: usize, skin: Option<&Skin>, out: &mut [CornerState]) -> (u8, bool) {
        debug_assert!(n <= out.len() && !f.is_through() && f.has_weights() == skin.is_some());
        let splat = f32x4::splat;
        let rows: [[f32; 4]; 4] = core::array::from_fn(|r| {
            [self.columns[0].to_array()[r], self.columns[1].to_array()[r], self.columns[2].to_array()[r], self.columns[3].to_array()[r]]
        });
        let srows: [[f32; 4]; 4] = core::array::from_fn(|r| {
            [self.sizes[0].to_array()[r], self.sizes[1].to_array()[r], self.sizes[2].to_array()[r], self.sizes[3].to_array()[r]]
        });
        let pos_kind = f.0 >> 7 & 3;
        let scale = f.position_scale();
        let mut all_past = 0x3fu8;
        let mut all_safe = true;
        let mut from = 0;
        while from < n {
            let count = (n - from).min(4);
            let mut px = [0.0f32; 4];
            let mut py = [0.0f32; 4];
            let mut pz = [0.0f32; 4];
            let mut sizes = [splat(0.0); 4];
            for lane in 0..4 {
                let idx = from + lane.min(count - 1);
                let ptr = unsafe { at.add(idx * stride) };
                match pos_kind {
                    3 => {
                        let v = unsafe { ptr.cast::<f32x4>().read_unaligned() }.to_array();
                        (px[lane], py[lane], pz[lane]) = (v[0], v[1], v[2]);
                    }
                    2 => {
                        let v = unsafe { ptr.cast::<i16x4>().read_unaligned() }.to_array();
                        (px[lane], py[lane], pz[lane]) = (f32::from(v[0]) * scale, f32::from(v[1]) * scale, f32::from(v[2]) * scale);
                    }
                    _ => {
                        let q = ptr.cast::<i8>();
                        unsafe {
                            px[lane] = f32::from(*q) * scale;
                            py[lane] = f32::from(*q.add(1)) * scale;
                            pz[lane] = f32::from(*q.add(2)) * scale;
                        }
                    }
                }
                if let Some(skin) = skin {
                    let (moved, size) = unsafe { skin.moves(ptr, [px[lane], py[lane], pz[lane]]) };
                    [px[lane], py[lane], pz[lane], _] = moved.to_array();
                    sizes[lane] = size;
                }
            }
            let (vx, vy, vz) = (f32x4::from_array(px), f32x4::from_array(py), f32x4::from_array(pz));
            let (mut ax, mut ay, mut az) = (vx.abs(), vy.abs(), vz.abs());
            if skin.is_some() {
                // What cancels out between bones was rounded at its full size.
                let of = |k: usize| f32x4::from_array(sizes.map(|size| size.to_array()[k]));
                (ax, ay, az) = (of(0), of(1), of(2));
            }
            let clip: [f32x4; 4] = core::array::from_fn(|r| {
                let m = rows[r];
                splat(m[0]) * vx + splat(m[1]) * vy + splat(m[2]) * vz + splat(m[3])
            });
            let sz: [f32x4; 4] = core::array::from_fn(|r| {
                let s = srows[r];
                splat(s[0]) * ax + splat(s[1]) * ay + splat(s[2]) * az + splat(s[3])
            });
            let err = sz.map(|s| s * splat(1.0 / 8192.0));
            let ew = err[3];
            let finite = sz[0].simd_lt(splat(1e18)) & sz[1].simd_lt(splat(1e18))
                & sz[2].simd_lt(splat(1e18)) & sz[3].simd_lt(splat(1e18));
            let mut past = [0u8; 4];
            let mut side = Mask::<i32, 4>::splat(false);
            let mut far = Mask::<i32, 4>::splat(false);
            let planes = [
                (clip[0] - clip[3], err[0]),
                (-clip[0] - clip[3], err[0]),
                (clip[1] - clip[3], err[1]),
                (-clip[1] - clip[3], err[1]),
                (clip[2] - clip[3], err[2]),
                (-clip[2] - clip[3], err[2]),
            ];
            for (plane, (over, e)) in planes.into_iter().enumerate() {
                let out_m = (finite & over.simd_gt(e + ew)).to_array();
                let bit = 1u8 << plane;
                for i in 0..count { if out_m[i] { past[i] |= bit; } }
                if plane < 4 && self.seen >> plane & 1 != 0 { side |= over.simd_gt(-e - ew); }
                if plane == 4 && self.seen >> plane & 1 != 0 { far |= over.simd_gt(-e - ew); }
            }
            let w_nonpos = (finite & Mask::splat(!self.near) & clip[3].simd_lt(splat(-2.0) * ew)).to_array();
            let clip_w = !clip[3].simd_gt(splat(2.0) * ew + splat(1e-12));
            let near_bad = if self.near { !(clip[2] + clip[3]).simd_gt(err[2] + ew) } else { Mask::splat(false) };
            let over_w = splat(1.0) / clip[3];
            let mut lo = [f32x4::splat(0.0); 3];
            let mut hi = [f32x4::splat(0.0); 3];
            for k in 0..3 {
                let ndc = clip[k] * over_w;
                let spare = (err[k] + ndc.abs() * ew) * over_w * splat(self.scale[k].abs() * 2.0);
                let pos = ndc * splat(self.scale[k]) + splat(self.centre[k]);
                lo[k] = pos - spare;
                hi[k] = pos + spare;
            }
            let screen_ok = lo[0].simd_gt(splat(2.0)) & lo[1].simd_gt(splat(2.0))
                & hi[0].simd_lt(splat(4093.0)) & hi[1].simd_lt(splat(4093.0));
            let depth_ok = lo[2].simd_gt(splat(self.depth[0])) & hi[2].simd_lt(splat(self.depth[1]));
            let safe = finite & !clip_w & !near_bad & !far & !side & screen_ok & depth_ok;
            let (fin_a, cw_a, nb_a, far_a, side_a, scr_a, safe_a) = (
                finite.to_array(), clip_w.to_array(), near_bad.to_array(),
                far.to_array(), side.to_array(), screen_ok.to_array(), safe.to_array(),
            );
            let (lo0, lo1, hi0, hi1) = (lo[0].to_array(), lo[1].to_array(), hi[0].to_array(), hi[1].to_array());
            for i in 0..count {
                let mut flags = past[i];
                if w_nonpos[i] { flags |= CornerState::W_NONPOS; }
                let (reason, box_xy) = if safe_a[i] {
                    flags |= CornerState::SAFE;
                    (Fallback::Unclassified, [lo0[i] - self.off[0] - 1.0, lo1[i] - self.off[1] - 1.0, hi0[i] - self.off[0] + 1.0, hi1[i] - self.off[1] + 1.0])
                } else {
                    let r = if !fin_a[i] { Fallback::NumericBounds }
                        else if cw_a[i] { Fallback::ClipW }
                        else if nb_a[i] { Fallback::NearPlane }
                        else if far_a[i] { Fallback::FarPlane }
                        else if side_a[i] { Fallback::SideClipPlane }
                        else if !scr_a[i] { Fallback::Screen }
                        else { Fallback::Depth };
                    (r, [0.0; 4])
                };
                out[from + i] = CornerState { flags, reason, box_xy };
                all_past &= past[i];
                all_safe &= safe_a[i];
            }
            from += 4;
        }
        (all_past, all_safe)
    }
}

/// Bones that move vertices.
pub(crate) struct Skin { bones: [[f32x4; 4]; 8], count: usize, kind: u32, scale: f32, position: usize }
impl Skin {
    /// For vertices of this format whose place is `position` bytes behind
    /// their weights.
    pub fn of(f: VertexFormat, bones: &[f32; 96], position: usize) -> Self {
        let of = |bone: &[f32; 12]| [0, 1, 2, 3].map(|k| f32x4::from_array([bone[3*k], bone[3*k + 1], bone[3*k + 2], 0.0]));
        Self { bones: core::array::from_fn(|i| of(&bones.as_chunks::<12>().0[i])), count: f.weight_count() as usize, kind: f.0 >> 9 & 3, scale: f.weight_scale(), position }
    }
    /// Where they move a vertex to, and the size of all that adds up to it.
    /// `place` is where that lies in memory, `at` what it says.
    #[inline(always)]
    unsafe fn moves(&self, place: *const u8, at: [f32; 3]) -> (f32x4, f32x4) {
        let weights = place.sub(self.position);
        let (mut sum, mut size) = (f32x4::splat(0.0), f32x4::splat(0.0));
        for (k, bone) in self.bones[..self.count].iter().enumerate() {
            let weight = self.scale*match self.kind {
                1 => f32::from(*weights.add(k)),
                2 => f32::from(weights.add(2*k).cast::<u16>().read_unaligned()),
                _ => weights.add(4*k).cast::<f32>().read_unaligned(),
            };
            if weight == 0.0 { continue }
            let terms = [bone[0]*f32x4::splat(at[0]), bone[1]*f32x4::splat(at[1]), bone[2]*f32x4::splat(at[2]), bone[3]];
            sum += (terms[0] + terms[1] + terms[2] + terms[3])*f32x4::splat(weight);
            size += (terms[0].abs() + terms[1].abs() + terms[2].abs() + terms[3].abs())*f32x4::splat(weight.abs());
        }
        (sum, size)
    }
}

/// Per-vertex frustum and GPU-admission state for `View::classify_vertices`.
#[derive(Clone, Copy)]
pub(crate) struct CornerState {
    /// Bits 0..6: definitely past clip plane 0..6 (with GE error margin).
    /// Bit 6 (`W_NONPOS`): `!near` and definitely `w <= 0` (with margin).
    /// Bit 7 (`SAFE`): safe for GPU mesh (finite, `w > 2*ew`, not near/seen-clipped, inside screen & depth).
    pub flags: u8,
    pub reason: Fallback,
    /// Conservative screen box `[lo_x, lo_y, hi_x, hi_y]` shifted by `-off` and expanded by `+-1.0`.
    pub box_xy: [f32; 4],
}
impl CornerState {
    pub const NONE: Self = Self { flags: 0, reason: Fallback::Unclassified, box_xy: [0.0; 4] };
    pub const W_NONPOS: u8 = 0x40;
    pub const SAFE: u8 = 0x80;
}

/// How many vectors the programs without lights or a generated coordinate
/// read, those with, and those with bones.
const PLAIN: usize = 14;
const SHADED: usize = 60;
pub const VECTORS: usize = SHADED + 24;
pub type Uniforms = [[f32; 4]; VECTORS];

/// What a draw's uniforms are made of, beside its registers.
pub struct Setup<'a> {
    pub place: &'a gesimd::Place,
    pub uv_scale: [f32; 2], pub uv_off: [f32; 2], pub material: u32,
    /// The rows of view and world matrix that a fog's depth takes, its end
    /// and slope.
    pub fog: Option<(&'a [f32; 16], f32, f32)>,
    pub lights: Option<&'a Lights>, pub lit: bool,
    pub texgen: u32, pub source: u32, pub projective: bool, pub which: [u32; 2],
    /// The coordinates and the normal of a format without, and what a normal
    /// of zeros counts as.
    pub texcoord: [f32; 2], pub normal: [f32; 3], pub zero_normal: f32,
    pub cull: u32,
}

/// Fills `out` and says which program reads it. `mesh` comes without its
/// vertices.
pub fn describe(ge: &GeState, f: VertexFormat, layout: &VertexLayout, s: &Setup, out: &mut Uniforms) -> Mesh {
    let three = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
    out[..4].copy_from_slice(&s.place.0);
    let weights = if f.has_weights() { f.weight_count() } else { 0 };
    out[5] = [0.0, 0.0, 0.0, if weights != 0 { f.weight_scale() } else { 0.0 }];
    (out[6], out[7]) = match s.fog {
        Some((v, end, slope)) => ([0.0, 0.0, slope, v[14] + end], [v[2], v[6], v[10], 0.0]),
        None => ([0.0, 0.0, 1.0, 1.0], [0.0; 4]),
    };
    out[7][3] = if layout.normal_offset.is_some() { f.normal_scale() } else { 0.0 };
    // A generated coordinate takes the vertex's as they are.
    let (uv_scale, uv_off) = if s.texgen != 0 { ([1.0; 2], [0.0; 2]) } else { (s.uv_scale, s.uv_off) };
    let by = f.texcoord_scale();
    out[8] = if layout.texcoord_offset.is_some() { [by*uv_scale[0], by*uv_scale[1], uv_off[0], uv_off[1]] }
        else { [0.0, 0.0, s.texcoord[0]*uv_scale[0] + uv_off[0], s.texcoord[1]*uv_scale[1] + uv_off[1]] };
    out[9] = s.material.to_le_bytes().map(f32::from);
    let kind = if layout.color_offset.is_some() { f.0 >> 2 & 7 } else { 0 };
    // One of the vertex's colours, of 16 bits or of 32, or the material's.
    out[4] = match kind { 0 => [0.0, 0.0, 1.0, 0.0], 7 => [0.0, 1.0, 0.0, 0.0], _ => [1.0, 0.0, 0.0, 0.0] };
    out[4][3] = f.position_scale();
    let (step, alpha, times, plus) = match kind {
        4 => ([32.0, 64.0, 32.0], 255.0, [8.0, 4.0, 8.0, 0.0], [0.25, 0.0625, 0.25, 0.0]),
        5 => ([32.0, 32.0, 32.0], 0.0, [8.0, 8.0, 8.0, 255.0], [0.25, 0.25, 0.25, 0.0]),
        _ => ([16.0, 16.0, 16.0], 0.0, [17.0; 4], [0.0; 4]),
    };
    out[10] = three(step.map(|v: f32| 1.0/v), 0.0);
    out[11] = three(step, alpha);
    (out[12], out[13]) = (times, plus);
    let mut vectors = PLAIN;
    let mut lights = 0;
    if s.lit || s.texgen != 0 {
        vectors = SHADED;
        out[PLAIN..SHADED].fill([0.0; 4]);
        out[14] = if layout.normal_offset.is_some() { [0.0; 4] } else { three(if s.normal.iter().all(|x| x.is_finite()) { s.normal } else { [0.0; 3] }, 1.0) };
        out[15] = [s.zero_normal; 4];
        if let Some(l) = s.lights { lights = l.describe(&mut out[16..SHADED], s.which); }
        if !s.lit { lights = 0; }
        if s.texgen == 1 {
            let t = &ge.matrices.texgen;
            for c in 0..3 { out[53 + c] = [t[c], t[3 + c], t[6 + c], t[9 + c]]; }
            if !s.projective { out[55] = [0.0, 0.0, 0.0, 1.0]; }
            let on = |source: &[u32]| if source.contains(&s.source) { 1.0 } else { 0.0 };
            out[56] = [on(&[0]), on(&[1]), on(&[2, 3]), on(&[2])];
        }
    }
    if weights != 0 {
        vectors = SHADED + if weights > 4 { 24 } else { 12 };
        let bones = &ge.matrices.bones;
        for i in 0..8 {
            for row in 0..3 {
                let b = &bones[12*i..12*i + 12];
                // One without a number in it is one no vertex goes by.
                out[SHADED + 3*i + row] = if i < weights as usize && b.iter().all(|x| x.is_finite()) { [b[row], b[3 + row], b[6 + row], b[9 + row]] } else { [0.0; 4] };
            }
        }
    }
    Mesh { vertices: core::ptr::null(), bytes: 0, stride: layout.size, format: f.0,
        position: layout.position_offset, texcoord: layout.texcoord_offset.unwrap_or(NOWHERE), color: layout.color_offset.unwrap_or(NOWHERE),
        normal: layout.normal_offset.unwrap_or(NOWHERE), weights: if weights != 0 { 0 } else { NOWHERE },
        lights, bones: match weights { 0 => 0, 1..=4 => 4, _ => 8 }, texgen: s.texgen, cull: s.cull,
        uniforms: out.as_ptr(), vectors: vectors as u32, serial: 0, first: 0 }
}

/// The corners of the pixels a mesh covers, for all that asks where a draw is.
/// Nobody has looked at its texture coordinates: a q of 0 says so.
pub fn corners(at: [f32; 4]) -> [Vertex; 2] {
    let corner = |x, y| Vertex { x, y, w: 1.0, q: 0.0, ..Vertex::default() };
    [corner(at[0], at[1]), corner(at[2], at[3])]
}

/// The depths, before they are cut to whole ones, that a draw with this range
/// surely keeps.
pub fn depths(minz: u32, maxz: u32, clip: bool) -> [f32; 2] {
    [if minz == 0 { if clip { f32::MIN } else { 0.0 } } else { minz as f32 },
     if maxz >= 65535 { if clip { f32::MAX } else { DEPTHS } } else { maxz as f32 }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_view(near: bool, depth: [f32; 2]) -> View {
        let mut m = [0.0f32; 16];
        m[0] = 1.0; m[5] = 1.0; m[10] = 1.0; m[15] = 1.0;
        View::of(&m, [240.0, -136.0, -32767.5], [2048.0, 2048.0, 32767.5], [1808.0, 1912.0], near, depth, [0.0, 0.0, 480.0, 272.0], f32::MAX)
    }

    #[test]
    fn classify_vertices_f32_i16_i8_and_edge_cases() {
        // Projection with w = -z so z = -10 gives w = 10, z = +10 gives w = -10.
        let m = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, -1.0, -1.0,
            0.0, 0.0, -2.0, 0.0,
        ];
        let v_clip = View::of(&m, [240.0, -136.0, -32767.5], [2048.0, 2048.0, 32767.5], [1808.0, 1912.0], true, [0.0, 65536.0], [0.0, 0.0, 480.0, 272.0], f32::MAX);
        let v_noclip = View::of(&m, [240.0, -136.0, -32767.5], [2048.0, 2048.0, 32767.5], [1808.0, 1912.0], false, [0.0, 65536.0], [0.0, 0.0, 480.0, 272.0], f32::MAX);

        // f32 positions: safe, w<=0 (behind camera), near-cut (z+w <= 0), safe far inside, NaN, Inf
        let f_pos: [[f32; 4]; 6] = [
            [0.0, 0.0, -10.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, -1000.0, 0.0],
            [f32::NAN, 0.0, -10.0, 0.0],
            [f32::INFINITY, 0.0, -10.0, 0.0],
        ];
        let mut bytes = Vec::with_capacity(f_pos.len() * 16 + 64);
        for p in &f_pos { for c in p { bytes.extend_from_slice(&c.to_le_bytes()); } }
        bytes.resize(bytes.len() + 64, 0);
        let f32_fmt = VertexFormat(3 << 7);
        let mut out = [CornerState::NONE; 6];
        let (all_past, all_safe) = v_clip.classify_vertices(f32_fmt, bytes.as_ptr(), 16, 6, None, &mut out);
        assert_eq!(all_past, 0);
        assert!(!all_safe);
        assert_ne!(out[0].flags & CornerState::SAFE, 0);
        assert_eq!(out[1].flags & CornerState::SAFE, 0);
        assert_eq!(out[1].flags & CornerState::W_NONPOS, 0);
        assert_eq!(out[1].reason, Fallback::ClipW);
        assert_eq!(out[2].flags & CornerState::SAFE, 0);
        assert_eq!(out[2].reason, Fallback::NearPlane);
        assert_ne!(out[3].flags & CornerState::SAFE, 0);
        for idx in [4, 5] {
            assert_eq!(out[idx].flags, 0);
            assert_eq!(out[idx].reason, Fallback::NumericBounds);
        }

        // With near = false, behind-camera vertex gets W_NONPOS.
        let mut out_nc = [CornerState::NONE; 6];
        v_noclip.classify_vertices(f32_fmt, bytes.as_ptr(), 16, 6, None, &mut out_nc);
        assert_ne!(out_nc[1].flags & CornerState::W_NONPOS, 0);
        assert_eq!(out_nc[1].flags & CornerState::SAFE, 0);

        // Far-plane, screen, and depth checks with identity matrix.
        let v_far = test_view(true, [0.0, 65536.0]);
        let v_depth = test_view(true, [20000.0, 40000.0]);
        let edge_pos: [[f32; 4]; 4] = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.9, 0.0],
        ];
        let mut ebytes = Vec::with_capacity(edge_pos.len() * 16 + 64);
        for p in &edge_pos { for c in p { ebytes.extend_from_slice(&c.to_le_bytes()); } }
        ebytes.resize(ebytes.len() + 64, 0);
        let mut eout = [CornerState::NONE; 4];
        v_far.classify_vertices(f32_fmt, ebytes.as_ptr(), 16, 4, None, &mut eout);
        assert_ne!(eout[0].flags & CornerState::SAFE, 0);
        assert_eq!(eout[1].reason, Fallback::FarPlane);
        assert_eq!(eout[2].reason, Fallback::Screen);
        let mut dout = [CornerState::NONE; 4];
        v_depth.classify_vertices(f32_fmt, ebytes.as_ptr(), 16, 4, None, &mut dout);
        assert_ne!(dout[0].flags & CornerState::SAFE, 0);
        assert_eq!(dout[3].reason, Fallback::Depth);

        // i16 and i8 formats (position scale 1/32768 and 1/128).
        let mut i16_buf = [0u8; 8 + 64];
        for (k, val) in [0i16, 0, -16384, 0].into_iter().enumerate() {
            i16_buf[2*k..2*k+2].copy_from_slice(&val.to_le_bytes());
        }
        let mut iout = [CornerState::NONE; 1];
        let (_, safe16) = v_far.classify_vertices(VertexFormat(2 << 7), i16_buf.as_ptr(), 8, 1, None, &mut iout);
        assert!(safe16);
        assert_ne!(iout[0].flags & CornerState::SAFE, 0);

        let mut i8_buf = [0u8; 4 + 64];
        i8_buf[2] = (-64i8) as u8;
        let (_, safe8) = v_far.classify_vertices(VertexFormat(1 << 7), i8_buf.as_ptr(), 4, 1, None, &mut iout);
        assert!(safe8);
        assert_ne!(iout[0].flags & CornerState::SAFE, 0);
    }

    /// Vertices that bones move are judged where these put them.
    #[test]
    fn bones_move_what_is_classified() {
        let mut seed = 7u32;
        let mut random = |most: f32| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; (seed as f32/u32::MAX as f32*2.0 - 1.0)*most };
        let view = test_view(true, [0.0, 65536.0]);
        let (mut safe, mut not) = (0, 0);
        for round in 0..4000 {
            let count = 1 + round % 8;
            // Weights as floats, whole numbers of 16 and of 8 bits.
            let kind = 1 + round as u32 % 3;
            let f = VertexFormat(3 << 7 | kind << 9 | (count as u32 - 1) << 14);
            let bones: [f32; 96] = core::array::from_fn(|_| random(0.7));
            let position = (f.weight_count()*[0, 1, 2, 4][kind as usize]).next_multiple_of(4) as usize;
            let (stride, at) = (position + 12, [0; 3].map(|_| random(1.0)));
            let mut bytes = vec![0u8; 5*stride + 64];
            let mut place = [0.0f64; 3];
            for i in 0..5 {
                let vertex = &mut bytes[i*stride..];
                for k in 0..count {
                    let weight = random(0.6).abs();
                    let exact = match kind {
                        1 => { let w = (weight*128.0) as u8; vertex[k] = w; f64::from(w)/128.0 }
                        2 => { let w = (weight*32768.0) as u16; vertex[2*k..2*k+2].copy_from_slice(&w.to_le_bytes()); f64::from(w)/32768.0 }
                        _ => { vertex[4*k..4*k+4].copy_from_slice(&weight.to_le_bytes()); f64::from(weight) }
                    };
                    if i == 4 { for row in 0..3 {
                        place[row] += exact*(f64::from(bones[12*k + 9 + row]) + (0..3).map(|c| f64::from(bones[12*k + 3*c + row])*f64::from(at[c])).sum::<f64>());
                    } }
                }
                for c in 0..3 { vertex[position + 4*c..position + 4*c + 4].copy_from_slice(&at[c].to_le_bytes()); }
            }
            let skin = Skin::of(f, &bones, position);
            let mut out = [CornerState::NONE; 5];
            view.classify_vertices(f, unsafe { bytes.as_ptr().add(position) }, stride, 5, Some(&skin), &mut out);
            let last = &out[4];
            let inside = place[2] > -1.0 && place[2] < 1.0;
            if last.flags & CornerState::SAFE != 0 {
                safe += 1;
                let (x, y) = (240.0*place[0] + 240.0, 136.0 - 136.0*place[1]);
                assert!(inside && x > f64::from(last.box_xy[0]) && x < f64::from(last.box_xy[2]) && y > f64::from(last.box_xy[1]) && y < f64::from(last.box_xy[3]), "{place:?} {last_box:?}", last_box = last.box_xy);
            } else {
                not += 1;
                assert!(place[2].abs() > 0.99, "{place:?}");
            }
            for plane in 0..6 { if last.flags >> plane & 1 != 0 {
                assert!([place[0], -place[0], place[1], -place[1], place[2], -place[2]][plane] > 1.0, "{place:?} {plane}");
            } }
        }
        assert!(safe > 1000 && not > 50, "{safe} {not}");
    }

    #[test]
    fn a_verdict_holds_for_every_corner() {
        let mut seed = 1u32;
        let mut random = |most: f32| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; (seed as f32/u32::MAX as f32*2.0 - 1.0)*most };
        let (mut inside, mut outside, mut unsure) = (0, 0, 0);
        for _ in 0..200_000 {
            let mut m = [0.0f32; 16];
            for (i, m) in m.iter_mut().enumerate() { *m = random(if i >= 12 { 6.0 } else { 1.0 }); }
            m[15] += 5.0;
            let near = random(1.0) > 0.0;
            let view = View::of(&m, [240.0, -136.0, -32767.5], [2048.0, 2048.0, 32767.5], [1808.0, 1912.0], near, depths(0, 65535, true), [0.0, 0.0, 480.0, 272.0], f32::MAX);
            let low = [0; 3].map(|_| random(4.0));
            let b = Bounds { low, high: low.map(|v| v + random(1.0).abs()) };
            let corners: [[f64; 4]; 8] = core::array::from_fn(|i| {
                let v = [0, 1, 2].map(|k| f64::from(if i >> k & 1 != 0 { b.high[k] } else { b.low[k] }));
                core::array::from_fn(|r| f64::from(m[r])*v[0] + f64::from(m[4 + r])*v[1] + f64::from(m[8 + r])*v[2] + f64::from(m[12 + r]))
            });
            let past = |plane: usize, [x, y, z, w]: [f64; 4]| [x, -x, y, -y, z, -z][plane] > w;
            match view.checked(&b) {
                Ok(Verdict::Outside) => {
                    outside += 1;
                    let missed = |c: &[f64; 4]| { let at = [240.0*c[0]/c[3] + 240.0, 136.0 - 136.0*c[1]/c[3]]; c[3] > 0.0 && (at[0] <= 0.0 || at[0] >= 480.0 || at[1] <= 0.0 || at[1] >= 272.0) };
                    assert!((0..6).any(|plane| corners.iter().all(|&c| past(plane, c))) || corners.iter().all(missed), "{corners:?}");
                }
                Ok(Verdict::Inside(at)) => {
                    inside += 1;
                    for c in corners {
                        assert!(c[3] > 0.0 && !past(4, c) && !(near && past(5, c)), "{c:?}");
                        let (x, y) = (240.0*c[0]/c[3] + 240.0, 136.0 - 136.0*c[1]/c[3]);
                        assert!(x > f64::from(at[0]) && x < f64::from(at[2]) && y > f64::from(at[1]) && y < f64::from(at[3]), "{x} {y} {at:?}");
                    }
                }
                _ => {
                    unsure += 1;
                    // Not where all of it is plainly in sight.
                    let plainly = corners.iter().all(|c| c[3] > 0.1 && c[..3].iter().all(|v| v.abs() < c[3]*0.99));
                    assert!(!plainly, "{corners:?}");
                }
            }
        }
        assert!(inside > 2_000 && outside > 20_000 && unsure > 2_000, "{inside} {outside} {unsure}");
    }
}
