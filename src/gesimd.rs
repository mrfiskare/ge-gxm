// SPDX-License-Identifier: GPL-3.0-or-later
//! The GE's float24 vertex arithmetic, four lanes at a time.
//!
//! The same integer steps as `nativeres_core::ge_math`, so results are equal
//! bit for bit; the lanes are integers wherever a console's vector unit
//! would treat small floats differently from its scalar one. Each function
//! gives `None` for numbers outside the plain range (not finite, denormal,
//! an exponent that leaves a float), which the caller works out one by one.

use core::simd::{num::{SimdFloat, SimdInt, SimdUint}, cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd}, Select, i32x4, u32x4, f32x4};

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
}
