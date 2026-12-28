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
pub struct Part { pub piece: Piece, pub triangles: u32, pub first: u32, pub vertices: u32, pub indices: u32, pub low: u32, pub bounds: Bounds, pub verdict: Verdict }

impl Part {
    pub const MOST: usize = 384;
    pub const NONE: Self = Self { piece: Piece::NONE, triangles: 0, first: 0, vertices: 0, indices: 0, low: 0, bounds: Bounds::EMPTY, verdict: Verdict::Unsure };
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
        Self { seen, sizes: columns.map(|c| c.abs()), columns, scale, centre, off, near, depth, scissor, tall }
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
        // The box's corners four at a time, those with the least z and those
        // with the most.
        let splat = f32x4::splat;
        let flat: [[f32x4; 2]; 4] = core::array::from_fn(|row| {
            let at = |k: usize| self.columns[k].to_array()[row];
            let (x, y, z) = ([at(0)*b.low[0], at(0)*b.high[0]], [at(1)*b.low[1], at(1)*b.high[1]], [at(2)*b.low[2], at(2)*b.high[2]]);
            let face = splat(at(3)) + f32x4::from_array([x[0], x[1], x[0], x[1]]) + f32x4::from_array([y[0], y[0], y[1], y[1]]);
            [face + splat(z[0]), face + splat(z[1])]
        });
        let [xs, ys, zs, ws] = flat;
        let mut past = 63u32;
        let (mut clip_w, mut near, mut far, mut side) = (false, false, false, false);
        for half in 0..2 {
            let (x, y, z, w) = (xs[half], ys[half], zs[half], ws[half]);
            for (plane, (over, e)) in [(x - w, ex), (-x - w, ex), (y - w, ey), (-y - w, ey), (z - w, ez), (-z - w, ez)].into_iter().enumerate() {
                if !over.simd_gt(splat(e + ew)).all() { past &= !(1 << plane); }
                if plane < 4 && self.seen >> plane & 1 != 0 { side |= over.simd_gt(splat(-e - ew)).any(); }
                if plane == 4 && self.seen >> plane & 1 != 0 { far |= over.simd_gt(splat(-e - ew)).any(); }
            }
            clip_w |= !w.simd_gt(splat(2.0*ew + 1e-12)).all();
            near |= self.near && !(z + w).simd_gt(splat(ez + ew)).all();
        }
        if past != 0 { return Ok(Verdict::Outside) }
        if clip_w { return Err(Fallback::ClipW) }
        if near { return Err(Fallback::NearPlane) }
        if far { return Err(Fallback::FarPlane) }
        if side { return Err(Fallback::SideClipPlane) }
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
        uniforms: out.as_ptr(), vectors: vectors as u32, serial: 0 }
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
