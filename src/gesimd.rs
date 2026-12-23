// SPDX-License-Identifier: GPL-3.0-or-later
//! The GE's float24 vertex arithmetic, four lanes at a time.
//!
//! The same integer steps as `nativeres_core::ge_math`, so results are equal
//! bit for bit; the lanes are integers wherever a console's vector unit
//! would treat small floats differently from its scalar one. Each function
//! gives `None` for numbers outside the plain range (not finite, denormal,
//! an exponent that leaves a float), which the caller works out one by one.

use core::simd::{num::{SimdFloat, SimdInt, SimdUint}, cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd}, Select, simd_swizzle, i32x4, u32x4, f32x4};

/// The exponent of no term: far below any other's.
const NONE: i32 = -100_000;

fn mantissa(bits: u32) -> u32 { 0x8000 | bits >> 8 & 0x7fff }
fn exponent(bits: u32) -> i32 { (bits >> 23 & 255) as i32 }

/// A matrix taken apart: what x, y, z and the translation each give to the
/// four coordinates.
#[derive(Clone, Copy)]
pub struct Matrix { mantissa: [u32x4; 4], exponent: [i32x4; 4], sign: [i32x4; 4] }

impl Matrix {
    /// `None` unless every number is a finite float24.
    pub fn of(m: &[f32; 16]) -> Option<Self> {
        if m.iter().any(|v| v.to_bits() & 255 != 0 || exponent(v.to_bits()) == 255) { return None }
        let row = |k: usize| u32x4::from_array(core::array::from_fn(|c| m[k*4 + c].to_bits()));
        let there = |k: usize| core::array::from_fn::<bool, 4, _>(|c| exponent(m[k*4 + c].to_bits()) != 0);
        let mut out = Self { mantissa: [u32x4::splat(0); 4], exponent: [i32x4::splat(NONE); 4], sign: [i32x4::splat(0); 4] };
        for k in 0..4 {
            let (bits, there) = (row(k), core::simd::Mask::<i32, 4>::from_array(there(k)));
            out.mantissa[k] = there.select(u32x4::splat(0x8000) | bits >> 8 & u32x4::splat(0x7fff), u32x4::splat(0));
            out.exponent[k] = there.select((bits >> 23 & u32x4::splat(255)).cast::<i32>() - i32x4::splat(269), i32x4::splat(NONE));
            out.sign[k] = bits.cast::<i32>() >> 31;
        }
        Some(out)
    }

    /// `ge_math::clip_component` for all four coordinates of a position.
    #[inline(always)]
    pub fn clip(&self, v: [f32; 3]) -> Option<[f32; 4]> { self.row([v[0], v[1], v[2], 1.0]) }

    /// `ge_math::combine(a, self)`.
    pub fn combined(&self, a: &[f32; 16]) -> Option<[f32; 16]> {
        let mut out = [0.0; 16];
        for (out, a) in out.as_chunks_mut::<4>().0.iter_mut().zip(a.as_chunks::<4>().0) { *out = self.row(*a)?; }
        Some(out)
    }

    /// One row of a product, each factor cut to a float24.
    #[inline(always)]
    fn row(&self, v: [f32; 4]) -> Option<[f32; 4]> {
        let bits = v.map(f32::to_bits);
        let exponents = bits.map(exponent);
        if exponents.contains(&255) { return None }
        let term = |k: usize| {
            let (m, e) = if exponents[k] == 0 { (0, NONE) } else { (mantissa(bits[k]), exponents[k]) };
            (self.mantissa[k] * u32x4::splat(m) >> 15, self.exponent[k] + i32x4::splat(e),
                self.sign[k] ^ i32x4::splat(bits[k] as i32 >> 31))
        };
        let terms = [term(0), term(1), term(2), term(3)];
        let top = terms[0].1.simd_max(terms[1].1).simd_max(terms[2].1.simd_max(terms[3].1));
        // Each term is cut toward zero at the largest one's last bit. A
        // mantissa has 17 bits at most, so 31 places leave nothing of it.
        let cut = |(m, e, sign): (u32x4, i32x4, i32x4)| {
            let m = (m >> (top - e).simd_min(i32x4::splat(31)).cast::<u32>()).cast::<i32>();
            (m ^ sign) - sign
        };
        let sum = cut(terms[0]) + cut(terms[1]) + (cut(terms[2]) + cut(terms[3]));
        let zero = sum.simd_eq(i32x4::splat(0));
        let a = sum.abs().cast::<u32>();
        // The top bit moved up to bit 31.
        let leading = zero.select(u32x4::splat(0), a.leading_zeros());
        let exponent = top - leading.cast::<i32>() + i32x4::splat(158);
        let plain = exponent.simd_gt(i32x4::splat(0)) & exponent.simd_lt(i32x4::splat(255));
        if !(plain | zero).all() { return None }
        let out = sum.cast::<u32>() & u32x4::splat(0x8000_0000) | exponent.cast::<u32>() << 23
            | (a << leading) >> 8 & u32x4::splat(0x7f_ff00);
        Some(zero.select(u32x4::splat(0), out).to_array().map(f32::from_bits))
    }
}

/// The exponent field of each lane is a normal float's.
#[inline(always)]
fn normal(exponent: u32x4) -> core::simd::Mask<i32, 4> { (exponent - u32x4::splat(1)).simd_lt(u32x4::splat(254)) }

/// `ge_math::product_to_f24` of normal float24s in each lane, and its
/// exponent field, which is only right if it is `normal`.
#[inline(always)]
fn product(a: u32x4, ea: u32x4, b: u32x4, eb: u32x4) -> (u32x4, u32x4) {
    let part = |v: u32x4| v >> 8 & u32x4::splat(0x7fff) | u32x4::splat(0x8000);
    let p = part(a) * part(b);
    let top = p >> 31;
    let exponent = ea + eb + top - u32x4::splat(127);
    let sign = (a ^ b) & u32x4::splat(0x8000_0000);
    (sign | exponent << 23 | (p >> (top + u32x4::splat(15)) & u32x4::splat(0x7fff)) << 8, exponent)
}

/// Numbers and their exponent fields: normal float24s and zeros.
type Lanes = (u32x4, u32x4);

/// A position and a normal through the bones their weights name, as
/// `gelight::skin` adds them up: x, y and z at a time, and each bone's
/// entries times its weight once for both.
#[inline(always)]
pub fn skin(bones: &[f32; 96], weights: &[f32], position: [f32; 3], normal: Option<[f32; 3]>) -> Option<([f32; 3], Option<[f32; 3]>)> {
    let field = |v: u32x4| v >> 23 & u32x4::splat(255);
    let (zero, none) = (u32x4::splat(0), core::simd::Mask::<i32, 4>::splat(false));
    // Not a number, or below the normal ones.
    let odd = |(v, e): Lanes| e.simd_eq(u32x4::splat(255)) | e.simd_eq(u32x4::splat(0)) & (v << 1).simd_ne(u32x4::splat(0));
    let all = |v: f32| { let v = u32x4::splat(v.to_bits() & !255); (v, field(v)) };
    let times = |a: Lanes, b: Lanes| {
        let (v, e) = product(a.0, a.1, b.0, b.1);
        let nothing = a.1.simd_eq(zero) | b.1.simd_eq(zero);
        ((nothing.select(zero, v), nothing.select(zero, e)), !(nothing | self::normal(e)))
    };
    let plus = |a: Lanes, b: Lanes| {
        let top = a.1.simd_max(b.1);
        let cut = |(v, e): Lanes| {
            let n = top - e + u32x4::splat(8);
            v & n.simd_lt(u32x4::splat(24)).select(u32x4::splat(!0) << n.simd_min(u32x4::splat(31)), u32x4::splat(0x8000_0000))
        };
        let sum = (f32x4::from_bits(cut(a)) + f32x4::from_bits(cut(b))).to_bits() & u32x4::splat(!255);
        // Floats this large add up to zero or to a normal float, exactly.
        let large = (top - u32x4::splat(33)).simd_lt(u32x4::splat(221));
        ((sum, field(sum)), !(large | top.simd_eq(zero)))
    };
    let (at, facing) = (position.map(all), normal.map(|n| n.map(all)));
    let mut wrong = at.iter().chain(facing.iter().flatten()).fold(none, |wrong, &v| wrong | odd(v));
    let (mut moved, mut turned) = ((zero, zero), (zero, zero));
    for (weight, bone) in weights.iter().zip(bones.as_chunks::<12>().0) {
        let weight = all(*weight);
        if weight.0.to_array()[0] << 1 == 0 { continue }
        wrong |= odd(weight);
        let mut entry = |column: usize| {
            let v = |row: usize| bone[3*column + row].to_bits() & !255;
            let v = u32x4::from_array([v(0), v(1), v(2), v(2)]);
            let (out, bad) = times(weight, (v, field(v)));
            wrong |= odd((v, field(v))) | bad;
            out
        };
        let (columns, translation) = ([entry(0), entry(1), entry(2)], entry(3));
        let mut add = |sum: &mut Lanes, term: Lanes| { let bad; (*sum, bad) = plus(*sum, term); wrong |= bad; };
        add(&mut moved, translation);
        let mut terms = [none; 6];
        for k in 0..3 {
            let (term, bad) = times(at[k], columns[k]);
            add(&mut moved, term);
            terms[k] = bad;
        }
        if let Some(facing) = &facing {
            for k in 0..3 {
                let (term, bad) = times(facing[k], columns[k]);
                add(&mut turned, term);
                terms[3 + k] = bad;
            }
        }
        for bad in terms { wrong |= bad; }
    }
    if wrong.any() { return None }
    let out = |(v, _): Lanes| { let v = v.to_array(); [v[0], v[1], v[2]].map(f32::from_bits) };
    Some((out(moved), normal.map(|_| out(turned))))
}

/// `skin` in the console's own floats, which keep more than the GE's do: for
/// the quick mode. `None` for what is no number.
#[inline(always)]
pub fn quick_skin(bones: &[f32; 96], weights: &[f32], position: [f32; 3], normal: Option<[f32; 3]>) -> Option<([f32; 3], Option<[f32; 3]>)> {
    let mut sum = [f32x4::splat(0.0); 3];
    for (weight, bone) in weights.iter().zip(bones.as_chunks::<12>().0) {
        if *weight == 0.0 { continue }
        let weight = f32x4::splat(*weight);
        for (sum, part) in sum.iter_mut().zip(bone.as_chunks::<4>().0) { *sum += f32x4::from_array(*part) * weight; }
    }
    // Three numbers a column, four a vector.
    let [a, b, c] = sum;
    let columns = [a, simd_swizzle!(a, b, [3, 4, 5, 5]), simd_swizzle!(b, c, [2, 3, 4, 4]), simd_swizzle!(c, [1, 2, 3, 3])];
    let turned = |v: [f32; 3]| columns[0]*f32x4::splat(v[0]) + columns[1]*f32x4::splat(v[1]) + columns[2]*f32x4::splat(v[2]);
    let (at, facing) = (turned(position) + columns[3], normal.map(turned));
    let finite = |v: f32x4| (v - v).simd_eq(f32x4::splat(0.0)).to_bitmask() & 7 == 7;
    if !finite(at) || !facing.is_none_or(finite) { return None }
    let three = |v: f32x4| { let v = v.to_array(); [v[0], v[1], v[2]] };
    Some((three(at), facing.map(three)))
}

/// The smallest and largest x and y of some corners: left, top, right,
/// bottom. One that is no number counts for nothing.
#[inline(always)]
pub fn reach(corners: impl Iterator<Item = [f32; 2]>) -> [f32; 4] {
    let mut low = f32x4::splat(f32::MAX);
    for [x, y] in corners {
        // Right and bottom the other way round: all four look for the least.
        let at = f32x4::from_array([x, y, x, y]);
        let at = f32x4::from_bits(at.to_bits() ^ u32x4::from_array([0, 0, 1 << 31, 1 << 31]));
        low = at.simd_lt(low).select(at, low);
    }
    let [left, top, right, bottom] = low.to_array();
    [left, top, -right, -bottom]
}

/// A viewport's scale and centre, for x, y and z.
#[derive(Clone, Copy)]
pub struct Viewport { scale: u32x4, scale_exponent: u32x4, centre: u32x4, centre_exponent: u32x4 }

impl Viewport {
    /// `None` unless every scale is a normal float24 and every centre one or
    /// a zero.
    pub fn of(scale: [f32; 3], centre: [f32; 3]) -> Option<Self> {
        let plain = |v: &f32| v.to_bits() & 255 == 0 && v.is_normal();
        if !scale.iter().all(plain) || !centre.iter().all(|v| plain(v) || *v == 0.0) { return None }
        let lanes = |v: [f32; 3]| u32x4::from_array([v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), 0x3f80_0000]);
        let (scale, centre) = (lanes(scale), lanes(centre));
        let field = |v: u32x4| v >> 23 & u32x4::splat(255);
        Some(Self { scale, scale_exponent: field(scale), centre, centre_exponent: field(centre) })
    }

    /// Where clip coordinates, cut to float24s, fall, `r` being the GE's
    /// reciprocal of w:
    /// `ge_math::add(product_to_f24(product_to_f24(c * r) * scale), centre)`.
    #[inline(always)]
    pub fn screen(&self, clip: [f32; 3], r: f32) -> Option<[f32; 3]> {
        if r.to_bits() & 255 != 0 || !r.is_normal() { return None }
        let clip = u32x4::from_array([clip[0].to_bits(), clip[1].to_bits(), clip[2].to_bits(), 0x3f80_0000]) & u32x4::splat(!255);
        let clip_exponent = clip >> 23 & u32x4::splat(255);
        let (over_w, first) = product(clip, clip_exponent, u32x4::splat(r.to_bits()), u32x4::splat(exponent(r.to_bits()) as u32));
        let (a, ea) = product(over_w, first, self.scale, self.scale_exponent);
        let (b, eb) = (self.centre, self.centre_exponent);
        let top = ea.simd_max(eb);
        // The smaller one is cut at the larger one's last bit, to a zero if
        // it has nothing above that.
        let cut = |v: u32x4, e: u32x4| {
            let n = top - e + u32x4::splat(8);
            let kept = u32x4::splat(!0) << n.simd_min(u32x4::splat(31));
            v & n.simd_lt(u32x4::splat(24)).select(kept, u32x4::splat(0x8000_0000))
        };
        let sum = f32x4::from_bits(cut(a, ea)) + f32x4::from_bits(cut(b, eb));
        // Floats this large add up to zero or to a normal float, exactly.
        let large = (top - u32x4::splat(33)).simd_lt(u32x4::splat(221));
        let plain = normal(clip_exponent) & normal(first) & normal(ea) & large;
        let zero = (clip << 1).simd_eq(u32x4::splat(0));
        if !(plain | zero & normal(eb)).all() { return None }
        let out = zero.select(b, sum.to_bits()).to_array();
        Some([f32::from_bits(out[0]), f32::from_bits(out[1]), f32::from_bits(out[2])])
    }
}

/// Where the quick mode puts a vertex: in plain floats, as the vertex programs
/// (mesh.cg) do, since what is drawn once there and once here is one surface.
/// They cannot have the GE's arithmetic, and need a third of the time without.
/// Rows of the place on the screen times w, x and y in sixteenths of a pixel,
/// and of w.
#[derive(Clone, Copy)]
pub struct Place(pub [[f32; 4]; 4]);
/// A little more, so that a whole number stays one.
const WHOLE: f32 = 1.0/128.0;
impl Place {
    /// `m`: world, view and projection matrix in one. `off`: what is taken off
    /// x and y, in sixteenths.
    pub fn of(m: &[f32; 16], scale: [f32; 3], centre: [f32; 3], off: [f32; 2]) -> Self {
        let row = |c: usize| f32x4::from_array([m[c], m[4 + c], m[8 + c], m[12 + c]]);
        let w = row(3);
        let place = |c: usize, times: f32, off: f32| (row(c)*f32x4::splat(scale[c]*times) + w*f32x4::splat(centre[c]*times - off)).to_array();
        Self([place(0, 16.0, off[0]), place(1, 16.0, off[1]), place(2, 1.0, 0.0), w.to_array()])
    }
    /// x and y in pixels and the depth over 65536, of a vertex in front of the
    /// near plane.
    #[inline(always)]
    pub fn at(&self, v: [f32; 3]) -> Option<[f32; 3]> {
        let [x, y, z, _] = self.four(v.map(|v| [v; 4]));
        (x[0] - x[0] == 0.0 && y[0] - y[0] == 0.0 && z[0] - z[0] == 0.0).then_some([x[0], y[0], z[0]])
    }
    #[inline(always)]
    fn four(&self, position: [[f32; 4]; 3]) -> [[f32; 4]; 4] {
        let [x, y, z] = position.map(f32x4::from_array);
        let row = |r: usize| { let m = self.0[r].map(f32x4::splat); m[0]*x + m[1]*y + (m[2]*z + m[3]) };
        let over = f32x4::splat(1.0)/row(3);
        let whole = |v: f32x4| {
            let v = v*over + f32x4::splat(WHOLE);
            // (As an integer it is cut towards zero.)
            let cut = v.cast::<i32>().cast::<f32>();
            cut - cut.simd_gt(v).select(f32x4::splat(1.0), f32x4::splat(0.0))
        };
        let depth = whole(row(2)).simd_max(f32x4::splat(0.0)).simd_min(f32x4::splat(65535.0));
        [(whole(row(0))*f32x4::splat(1.0/16.0)).to_array(), (whole(row(1))*f32x4::splat(1.0/16.0)).to_array(),
            (depth*f32x4::splat(1.0/65536.0)).to_array(), over.to_array()]
    }
    /// Moves four vertices from where the GE's arithmetic has them.
    #[inline(always)]
    pub fn move_all(&self, position: [[f32; 4]; 3], placed: &mut Placed) {
        [placed.x, placed.y, placed.z, _] = self.four(position);
    }
}

/// A matrix and a viewport for four positions at a time: `Matrix::clip` and
/// `Viewport::screen` of each, bit for bit.
pub struct Four { mantissa: [[u32; 4]; 4], exponent: [[i32; 4]; 4], sign: [[i32; 4]; 4], scale: [u32; 4], centre: [u32; 4], off: [f32; 2] }

/// Four vertices: clip coordinates, screen coordinates (x and y in the
/// buffer, z from 0 to 1), the GE's reciprocal of w, the planes each is past
/// (`Corner::outside`) and whether it is `plain`: in front of the near plane
/// and well inside the GE's screen. One that is not `known` has numbers that
/// are not all in the plain range, and nothing else said of it holds.
pub struct Placed { pub x: [f32; 4], pub y: [f32; 4], pub z: [f32; 4], pub w: [f32; 4], pub r: [f32; 4], pub outside: [u32; 4], #[cfg_attr(not(test), allow(dead_code))] pub known: [i32; 4], pub plain: [i32; 4] }

impl Four {
    /// `off`: what is taken off x and y, in sixteenths.
    pub fn of(matrix: &Matrix, viewport: &Viewport, off: [f32; 2]) -> Self {
        Self { mantissa: matrix.mantissa.map(|v| v.to_array()), exponent: matrix.exponent.map(|v| v.to_array()),
            sign: matrix.sign.map(|v| v.to_array()), scale: viewport.scale.to_array(), centre: viewport.centre.to_array(), off }
    }

    #[inline(always)]
    pub fn place(&self, position: [[f32; 4]; 3], depth_clip_off: bool) -> Placed {
        type M = core::simd::Mask<i32, 4>;
        let zero = u32x4::splat(0);
        let field = |v: u32x4| v >> 23 & u32x4::splat(255);
        let v = position.map(|v| f32x4::from_array(v).to_bits());
        let fields = v.map(field);
        let mut plain = M::splat(true);
        for e in fields { plain &= e.simd_ne(u32x4::splat(255)); }
        let there = fields.map(|e| e.simd_ne(zero));
        let mantissas: [u32x4; 3] = core::array::from_fn(|k| there[k].select(v[k] >> 8 & u32x4::splat(0x7fff) | u32x4::splat(0x8000), zero));
        let exponents: [i32x4; 3] = core::array::from_fn(|k| there[k].select(fields[k].cast::<i32>(), i32x4::splat(NONE)));
        let signs = v.map(|v| v.cast::<i32>() >> 31);
        // As `Matrix::row`, a coordinate at a time.
        let mut clip = [zero; 4];
        let mut clip_exponent = [zero; 4];
        for c in 0..4 {
            let term = |k: usize| ((u32x4::splat(self.mantissa[k][c]) * mantissas[k]) >> 15,
                i32x4::splat(self.exponent[k][c]) + exponents[k], i32x4::splat(self.sign[k][c]) ^ signs[k]);
            let terms = [term(0), term(1), term(2), (u32x4::splat(self.mantissa[3][c]),
                i32x4::splat(self.exponent[3][c].saturating_add(127)), i32x4::splat(self.sign[3][c]))];
            let top = terms[0].1.simd_max(terms[1].1).simd_max(terms[2].1.simd_max(terms[3].1));
            let cut = |(m, e, sign): (u32x4, i32x4, i32x4)| {
                let m = (m >> (top - e).simd_min(i32x4::splat(31)).cast::<u32>()).cast::<i32>();
                (m ^ sign) - sign
            };
            let sum = cut(terms[0]) + cut(terms[1]) + (cut(terms[2]) + cut(terms[3]));
            let nothing = sum.simd_eq(i32x4::splat(0));
            let a = sum.abs().cast::<u32>();
            let leading = nothing.select(zero, a.leading_zeros());
            let exponent = top - leading.cast::<i32>() + i32x4::splat(158);
            plain &= exponent.simd_gt(i32x4::splat(0)) & exponent.simd_lt(i32x4::splat(255)) | nothing;
            let out = sum.cast::<u32>() & u32x4::splat(0x8000_0000) | exponent.cast::<u32>() << 23
                | (a << leading) >> 8 & u32x4::splat(0x7f_ff00);
            clip[c] = nothing.select(zero, out);
            clip_exponent[c] = nothing.select(zero, exponent.cast::<u32>());
        }
        let known = plain;
        let [cx, cy, cz, cw] = clip.map(f32x4::from_bits);
        let bit = |past: M, bit: i32| past.to_simd() & i32x4::splat(bit);
        let outside = (bit(cx.simd_gt(cw), 1) | bit((-cx).simd_gt(cw), 2) | bit(cy.simd_gt(cw), 4)
            | bit((-cy).simd_gt(cw), 8) | bit(cz.simd_gt(cw), 16) | bit((-cz).simd_gt(cw), 32)).cast::<u32>();
        let outside = known.select(outside, zero);
        // `ge_math::recip`, for a w whose reciprocal is a normal number.
        plain &= (clip_exponent[3] - u32x4::splat(20)).simd_lt(u32x4::splat(210)) & cw.simd_gt(f32x4::splat(0.0)) & cz.simd_ge(-cw);
        let index = clip[3] >> 8 & u32x4::splat(0x7fff);
        let entry = (index >> 8).to_array().map(|i| nativeres_core::ge_math::RECIP[i as usize & 127]);
        let (b, m) = (i32x4::from_array(entry.map(|e| e.0)), i32x4::from_array(entry.map(|e| e.1)));
        let q = (b * i32x4::splat(64) + i32x4::splat(63) + m * (index & u32x4::splat(255)).cast::<i32>()) >> 7;
        let r = q.cast::<f32>().to_bits() + ((u32x4::splat(111) - clip_exponent[3]) << 23);
        plain &= (r & u32x4::splat(255)).simd_eq(zero);
        let r_exponent = field(r);
        // As `Viewport::screen`, a coordinate at a time.
        let mut at = [f32x4::splat(0.0); 3];
        for k in 0..3 {
            let (over_w, first) = product(clip[k], clip_exponent[k], r, r_exponent);
            let (a, ea) = product(over_w, first, u32x4::splat(self.scale[k]), u32x4::splat(self.scale[k] >> 23 & 255));
            let (b, eb) = (u32x4::splat(self.centre[k]), u32x4::splat(self.centre[k] >> 23 & 255));
            let top = ea.simd_max(eb);
            let cut = |v: u32x4, e: u32x4| {
                let n = top - e + u32x4::splat(8);
                let kept = u32x4::splat(!0) << n.simd_min(u32x4::splat(31));
                v & n.simd_lt(u32x4::splat(24)).select(kept, u32x4::splat(0x8000_0000))
            };
            let sum = f32x4::from_bits(cut(a, ea)) + f32x4::from_bits(cut(b, eb));
            let large = (top - u32x4::splat(33)).simd_lt(u32x4::splat(221));
            let nothing = clip_exponent[k].simd_eq(zero);
            plain &= normal(first) & normal(ea) & large | nothing & normal(eb);
            at[k] = nothing.select(f32x4::from_bits(b), sum);
        }
        // Away from the ends of the GE's screen, where it is only a matter of
        // rounding whether a corner is on it.
        for v in &at[..2] { plain &= v.simd_ge(f32x4::splat(1.0)) & v.simd_le(f32x4::splat(4094.0)); }
        if depth_clip_off { plain &= at[2].simd_ge(f32x4::splat(0.0)) & at[2].simd_lt(f32x4::splat(65536.0)); }
        let place = |k: usize| {
            // Positive where it is plain, so this rounds down.
            let whole = (at[k] * f32x4::splat(16.0)).cast::<i32>().cast::<f32>();
            ((whole - f32x4::splat(self.off[k])) * f32x4::splat(1.0/16.0)).to_array()
        };
        let depth = at[2].simd_max(f32x4::splat(0.0)).simd_min(f32x4::splat(65535.0)).cast::<i32>().cast::<f32>() * f32x4::splat(1.0/65536.0);
        Placed { x: place(0), y: place(1), z: depth.to_array(), w: cw.to_array(), r: f32x4::from_bits(r).to_array(),
            outside: outside.to_array(), known: known.to_simd().to_array(), plain: plain.to_simd().to_array() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativeres_core::ge_math;

    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        /// Mostly numbers a game has, some anywhere in the format.
        fn float(&mut self) -> f32 {
            let bits = self.next();
            match self.next() % 16 {
                0 => f32::from_bits(bits),
                1 => 0.0,
                2 => -0.0,
                3 => [1.0, -1.0, 0.5, 240.0, -136.0, 2048.0][bits as usize % 6],
                _ => f32::from_bits(bits & 0x807f_ffff | (107 + self.next() % 40) << 23),
            }
        }
        fn float24(&mut self) -> f32 { ge_math::truncate24(self.float()) }
    }

    /// The quick mode's floats give the GE's numbers but for its rounding,
    /// which cuts each step to 16 bits.
    #[test]
    fn quick_bones_are_close_to_the_ge_s() {
        let mut r = Random(7);
        let mut some = |size: f32| ge_math::truncate24(((r.next() >> 8) as f32 / (1 << 23) as f32 - 1.0) * size);
        for _ in 0..20_000 {
            let bones: [f32; 96] = core::array::from_fn(|i| some(if i % 12 < 9 { 1.0 } else { 20.0 }));
            let weights: [f32; 8] = core::array::from_fn(|_| some(1.0).abs());
            let (position, normal) = ([some(50.0), some(50.0), some(50.0)], [some(1.0), some(1.0), some(1.0)]);
            let exact = skin(&bones, &weights, position, Some(normal)).unwrap();
            let quick = quick_skin(&bones, &weights, position, Some(normal)).unwrap();
            for i in 0..3 {
                assert!((exact.0[i] - quick.0[i]).abs() < 0.5, "{exact:?} {quick:?}");
                assert!((exact.1.unwrap()[i] - quick.1.unwrap()[i]).abs() < 0.01, "{exact:?} {quick:?}");
            }
        }
        assert!(quick_skin(&[f32::INFINITY; 96], &[1.0], [1.0; 3], None).is_none());
    }

    #[test]
    fn clip_is_the_ge_s() {
        let (mut random, mut plain) = (Random(0x1234_5678_9abc_def1), 0);
        for _ in 0..60_000 {
            let mut m: [f32; 16] = core::array::from_fn(|_| random.float24());
            if random.next() & 1 == 0 { for v in &mut m { if random.next() & 1 == 0 { *v = 0.0; } } }
            for _ in 0..8 {
                let mut v = [random.float(), random.float(), random.float()];
                // Terms that cancel.
                if random.next() & 7 == 0 { v[1] = -v[0]; for c in 0..4 { m[4 + c] = m[c]; } }
                let Some(matrix) = Matrix::of(&m) else { continue };
                let Some(clip) = matrix.clip(v) else { continue };
                plain += 1;
                for c in 0..4 { assert_eq!(clip[c].to_bits(), ge_math::clip_component(v, &m, c).to_bits(), "{v:?} {m:?} {c}"); }
            }
        }
        assert!(plain > 200_000, "{plain}");
    }

    #[test]
    fn skin_is_the_ge_s() {
        let (mut random, mut plain) = (Random(0x5ca1_ab1e_0bad_cafe), 0);
        let mut ge = nativeres_core::ge_state::GeState::new();
        for round in 0..60_000u32 {
            // Bones of a game, and any numbers at all.
            for v in ge.matrices.bones.iter_mut() { *v = match random.next() & 7 { 0 => 0.0, 1 => 1.0, 2 => -0.0, _ => random.float24() }; }
            let weights: [f32; 8] = core::array::from_fn(|_| match random.next() & 7 {
                0 => 0.0, 1 => 1.0, 2 => random.float(), _ => (random.next() & 255) as f32/128.0 });
            let weights = &weights[..1 + round as usize % 8];
            let position = [0; 3].map(|_| random.float());
            // A normal that cancels some of it.
            let normal = [0; 3].map(|_| if random.next() & 3 == 0 { -position[0] } else { random.float() });
            let Some((moved, turned)) = skin(&ge.matrices.bones, weights, position, (round & 1 == 0).then_some(normal)) else { continue };
            plain += 1;
            let bits = |v: [f32; 3]| v.map(f32::to_bits);
            assert_eq!(bits(moved), bits(crate::gelight::skin(&ge, weights, position, true)), "{weights:?} {position:?}");
            if let Some(turned) = turned { assert_eq!(bits(turned), bits(crate::gelight::skin(&ge, weights, normal, false)), "{weights:?} {normal:?}"); }
        }
        assert!(plain > 10_000, "{plain}");
    }

    #[test]
    fn combined_is_the_ge_s() {
        let (mut random, mut plain) = (Random(0x0dd_ba11_5eed_0001), 0);
        for _ in 0..100_000 {
            let [a, b]: [[f32; 16]; 2] = core::array::from_fn(|_| core::array::from_fn(|_| match random.next() & 3 {
                0 => [0.0, 1.0][random.next() as usize & 1],
                _ => random.float24(),
            }));
            let Some(product) = Matrix::of(&b).and_then(|b| b.combined(&a)) else { continue };
            plain += 1;
            assert_eq!(product.map(f32::to_bits), ge_math::combine(&a, &b).map(f32::to_bits), "{a:?} {b:?}");
        }
        assert!(plain > 5_000, "{plain}");
    }

    #[test]
    fn screen_is_the_ge_s() {
        let (mut random, mut plain) = (Random(0xfeed_beef_1234_5671), 0);
        for _ in 0..400_000 {
            let (scale, centre) = ([0; 3].map(|_| random.float24()), [0; 3].map(|_| random.float24()));
            let Some(viewport) = Viewport::of(scale, centre) else { continue };
            let (clip, w) = ([0; 3].map(|_| random.float()), random.float24());
            if !w.is_normal() || exponent(w.to_bits()) >= 253 { continue }
            let r = ge_math::recip(w);
            let Some(at) = viewport.screen(clip, r) else { continue };
            plain += 1;
            for k in 0..3 {
                let over_w = ge_math::product_to_f24(f64::from(ge_math::truncate24(clip[k])) * f64::from(r));
                let want = ge_math::add(ge_math::product_to_f24(f64::from(over_w) * f64::from(scale[k])), centre[k]);
                assert_eq!(at[k].to_bits(), want.to_bits(), "{clip:?} {w} {scale:?} {centre:?} {k}");
            }
        }
        assert!(plain > 100_000, "{plain}");
    }

    /// Plain floats put a vertex where numbers without an end would, but for
    /// one step where that is at a step's edge.
    #[test]
    fn a_quick_place_is_the_true_one() {
        let mut r = Random(9);
        let mut off_by_one = 0;
        for _ in 0..20_000 {
            let mut within = |low: f32, high: f32| low + (high - low)*(r.next() >> 8) as f32/16_777_216.0;
            let m: [f32; 16] = core::array::from_fn(|i| if i == 15 { within(10.0, 20.0) } else { within(-1.0, 1.0) });
            let v: [f32; 3] = core::array::from_fn(|_| within(-3.0, 3.0));
            let (scale, centre, off) = ([240.0, -136.0, -32767.5], [2048.0, 2048.0, 32767.5], [28928.0, 30592.0]);
            let [x, y, z] = Place::of(&m, scale, centre, off).at(v).unwrap();
            let sum = |c: usize| (0..3).map(|k| f64::from(m[4*k + c])*f64::from(v[k])).sum::<f64>() + f64::from(m[12 + c]);
            let at = |c: usize| sum(c)/sum(3)*f64::from(scale[c]) + f64::from(centre[c]);
            for (is, was) in [(x*16.0, (at(0)*16.0 - f64::from(off[0]) + 1.0/128.0).floor()), (y*16.0, (at(1)*16.0 - f64::from(off[1]) + 1.0/128.0).floor()),
                (z*65536.0, (at(2) + 1.0/128.0).floor().clamp(0.0, 65535.0))] {
                assert!((f64::from(is) - was).abs() <= 1.0, "{is} {was}");
                off_by_one += (f64::from(is) != was) as u32;
            }
        }
        assert!(off_by_one < 600, "{off_by_one}");
    }
    #[test]
    fn four_at_a_time_are_the_same_as_one() {
        let (mut random, mut plain, mut known) = (Random(0x0f0f_1234_9e37_79b9), 0, 0);
        for round in 0..60_000 {
            // A game's matrix, or any.
            let m: [f32; 16] = if round & 3 == 0 { core::array::from_fn(|_| random.float24()) } else {
                let mut some = |size: f32| ge_math::truncate24(((random.next() >> 8) as f32 / (1 << 23) as f32 - 1.0) * size);
                core::array::from_fn(|i| if i < 12 { some(2.0) } else if i == 15 { 4.0 + some(5.0) } else { some(3.0) })
            };
            let (scale, centre) = ([240.0, -136.0, -32767.0].map(ge_math::truncate24), [2048.0, 2048.0, [32767.0, 0.0][round & 1]].map(ge_math::truncate24));
            let (Some(matrix), Some(viewport)) = (Matrix::of(&m), Viewport::of(scale, centre)) else { continue };
            let position: [[f32; 4]; 3] = core::array::from_fn(|_| core::array::from_fn(|_| match random.next() & 31 {
                0 => random.float(), 1 => 0.0, _ => ((random.next() >> 8) as f32 / (1 << 23) as f32 - 1.0) * 2.0 }));
            let four = Four::of(&matrix, &viewport, [1808.0*16.0, 1912.0*16.0]).place(position, round & 2 == 0);
            for i in 0..4 {
                let clip = matrix.clip([0, 1, 2].map(|k| position[k][i]));
                if four.known[i] == 0 { assert_eq!((four.outside[i], four.plain[i]), (0, 0)); continue }
                let [x, y, z, w] = clip.unwrap();
                known += 1;
                let corner = crate::geclip::Corner { v: nativeres_core::transform::ClipVertex { x, y, z, w, ..Default::default() }, ..Default::default() };
                assert_eq!((four.w[i].to_bits(), four.outside[i]), (w.to_bits(), corner.outside()));
                if four.plain[i] == 0 { continue }
                plain += 1;
                let r = ge_math::recip(w);
                let at = viewport.screen([x, y, z], r).unwrap();
                assert!(w > 0.0 && corner.v.visible());
                assert_eq!(four.r[i].to_bits(), r.to_bits());
                assert_eq!(four.x[i], (ge_math::floor(at[0]*16.0) - 1808.0*16.0)/16.0);
                assert_eq!(four.y[i], (ge_math::floor(at[1]*16.0) - 1912.0*16.0)/16.0);
                assert_eq!(four.z[i], at[2].clamp(0.0, 65535.0) as u32 as f32/65536.0);
            }
        }
        assert!(plain > 50_000 && known > 100_000, "{plain} {known}");
    }
}
