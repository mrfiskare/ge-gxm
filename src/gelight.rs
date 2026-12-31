// SPDX-License-Identifier: GPL-3.0-or-later
//! The GE's own lighting arithmetic, as measured on a PSP.
//!
//! Translated from PPSSPP's `GPU/Software/Lighting.cpp`,
//! `GPU/Software/GEMath.{h,cpp}` and `GPU/Common/TransformCommon.h`
//! (Copyright 2013- PPSSPP Project, GPL-2.0-or-later), distributed here
//! under GPL-3.0-or-later. Light colours are 9-bit factors (`2c + 1`)
//! multiplied and shifted like the GE's colour unit; vectors go through
//! float24 products summed like a matrix row, the GE's reciprocal and its
//! reciprocal square root, and its `pow` is Mitchell's approximation on
//! the float's bits.

use core::simd::{i32x4, cmp::SimdOrd};
use nativeres_core::ge_math::{add, pow2, product_to_f24, recip, truncate24};
use super::UsedBits;
use nativeres_core::ge_state::{float24, GeState};

/// One term of a row sum: `mantissa x 2^lsb` (`GERowTerm`).
#[derive(Clone, Copy)]
struct Term {
    mantissa: i32,
    lsb: i32,
}
const NO_TERM: Term = Term { mantissa: 0, lsb: i32::MIN };

/// `f x 2^e`, exactly (`ScaleByPow2Exact`).
fn scale_pow2(f: f32, e: i32) -> f32 {
    let bits = f.to_bits();
    let field = ((bits >> 23) & 0xFF) as i32;
    if field == 0 || field == 255 || field + e < 1 || field + e > 254 {
        // Denormal, infinite or out of range: go through a double.
        return (f as f64 * pow2(e.clamp(-1022, 1023))) as f32;
    }
    f32::from_bits(bits.wrapping_add((e as u32) << 23))
}

/// The exact product of two float24s, truncated 15 bits below their
/// exponents combined (`GEProduct`). Zero and denormals give no term.
fn product(a: f32, b: f32) -> Term {
    let (ba, bb) = (a.to_bits(), b.to_bits());
    let (ea, eb) = (((ba >> 23) & 0xFF) as i32, ((bb >> 23) & 0xFF) as i32);
    if ea == 0 || eb == 0 {
        return NO_TERM;
    }
    let ma = u64::from((ba & 0x007F_FFFF) | 0x0080_0000);
    let mb = u64::from((bb & 0x007F_FFFF) | 0x0080_0000);
    let m = ((ma * mb) >> 31) as i32;
    Term { mantissa: if (ba ^ bb) & 0x8000_0000 != 0 { -m } else { m }, lsb: (ea - 127) + (eb - 127) - 15 }
}

/// A row as the GE sums it (`GERowSum`): every term truncated to the bit
/// weight of the largest, added exactly, the sum a float24.
fn row_sum(terms: &[Term]) -> f32 {
    let mut lsb = i32::MIN;
    for term in terms {
        lsb = lsb.max(term.lsb);
    }
    let mut sum: i32 = 0;
    for term in terms {
        if term.mantissa == 0 {
            continue;
        }
        let shift = lsb - term.lsb;
        if shift < 32 {
            sum += if term.mantissa < 0 { -((-term.mantissa) >> shift) } else { term.mantissa >> shift };
        }
    }
    if sum == 0 {
        return 0.0;
    }
    truncate24(scale_pow2(sum as f32, lsb))
}

/// How a light's numbers are worked out: as the GE does, or for the quick mode
/// in the console's own floats, which keep more of each.
pub trait Arithmetic {
    /// The products of each pair, added up.
    fn sum<const N: usize>(terms: [(f32, f32); N]) -> f32;
    fn times(a: f32, b: f32) -> f32;
    fn add(a: f32, b: f32) -> f32;
    fn cut(v: f32) -> f32;
    fn recip(v: f32) -> f32;
    /// Of a positive finite number.
    fn rsqrt(v: f32) -> f32;
    fn pow(v: f32, e: f32) -> f32;
}
pub struct Exact;
impl Arithmetic for Exact {
    #[inline(always)]
    fn sum<const N: usize>(terms: [(f32, f32); N]) -> f32 { row_sum(&terms.map(|(a, b)| product(a, b))) }
    #[inline(always)]
    fn times(a: f32, b: f32) -> f32 { product_to_f24(f64::from(a) * f64::from(b)) }
    #[inline(always)]
    fn add(a: f32, b: f32) -> f32 { add(a, b) }
    #[inline(always)]
    fn cut(v: f32) -> f32 { truncate24(v) }
    #[inline(always)]
    fn recip(v: f32) -> f32 { recip(v) }
    #[inline(always)]
    fn rsqrt(v: f32) -> f32 { rsqrt(v) }
    #[inline(always)]
    fn pow(v: f32, e: f32) -> f32 { light_pow(v, e) }
}
pub struct Quick;
impl Arithmetic for Quick {
    #[inline(always)]
    fn sum<const N: usize>(terms: [(f32, f32); N]) -> f32 { terms[1..].iter().fold(terms[0].0 * terms[0].1, |sum, (a, b)| sum + a * b) }
    #[inline(always)]
    fn times(a: f32, b: f32) -> f32 { a * b }
    #[inline(always)]
    fn add(a: f32, b: f32) -> f32 { a + b }
    #[inline(always)]
    fn cut(v: f32) -> f32 { v }
    #[inline(always)]
    fn recip(v: f32) -> f32 { 1.0 / v }
    #[inline(always)]
    fn rsqrt(v: f32) -> f32 { 1.0 / core::f32::math::sqrt(v) }
    /// The same approximation as the GE's, on the float's bits.
    #[inline(always)]
    fn pow(v: f32, e: f32) -> f32 {
        if e <= 0.0 { return 1.0 }
        if !(v > 0.0) { return v }
        let t = (e * (v.to_bits() as i32 - 0x3F80_0000) as f32) as i32;
        f32::from_bits(t.saturating_add(0x3F80_0000).clamp(0, 0x7F7F_FFFF) as u32)
    }
}

/// The GE's dot product of three float24s (`GEDot3`).
#[inline(always)]
fn dot3<A: Arithmetic>(a: [f32; 3], b: [f32; 3]) -> f32 {
    A::sum([0, 1, 2].map(|i| (A::cut(a[i]), A::cut(b[i]))))
}

/// The GE's reciprocal square root (`GERsqrt`): a table for the exponent's
/// parity, interpolated by the low eight mantissa bits. `d` must be a
/// positive normal float24.
fn rsqrt(d: f32) -> f32 {
    let bits = d.to_bits();
    let i = ((bits >> 8) & 0x7FFF) as i32;
    let e = (((bits >> 23) & 0xFF) as i32) - 127;
    let (b, m) = RSQRT[(e & 1) as usize][(i >> 8) as usize];
    let q = (64 * b + 63 + m * (i & 255)) >> 7;
    // ScaleByPow2 with no sign change.
    scale_pow2(q as f32, -16 - (e >> 1))
}

/// `GENormalize4` of a three-vector: each component times the GE's
/// reciprocal square root of the squared length, truncated. Returns the
/// length (zero leaves the vector alone).
#[inline(always)]
fn normalize<A: Arithmetic>(v: &mut [f32; 3], d2: f32) -> f32 {
    if !(d2 > 0.0) || !d2.is_finite() {
        return 0.0;
    }
    let r = A::rsqrt(d2);
    for value in v.iter_mut() {
        *value = A::sum([(A::cut(r), A::cut(*value))]);
    }
    A::times(d2, r)
}

/// `v` normalized, a zero vector left as it is: what the GE's normalized
/// normal texgen source takes (`GENormalize4`, whose comment in PPSSPP's
/// TransformUnit.cpp notes it does not fall back to (0, 0, 1)).
pub fn normalized(mut v: [f32; 3]) -> [f32; 3] {
    let length2 = dot3::<Exact>(v, v);
    normalize::<Exact>(&mut v, length2);
    v
}

/// `v . n` for an unnormalized `n`, scaled by its reciprocal length
/// (`GENormalDot`).
#[inline(always)]
fn normal_dot<A: Arithmetic>(v: [f32; 3], n: [f32; 3], n_rsqrt: f32) -> f32 {
    A::times(dot3::<A>(v, n), n_rsqrt)
}

/// The GE's lighting `pow` (`GELightPow`): Mitchell's approximation on the
/// float's bits, the product exact and truncated toward zero to units of
/// 16 in the bits.
fn light_pow(v: f32, e: f32) -> f32 {
    if e <= 0.0 {
        return 1.0;
    }
    if v > 0.0 {
        let ix = v.to_bits() as i32;
        let scaled = f64::from(e) * f64::from(ix - 0x3F80_0000) * (1.0 / 16.0);
        let t = (scaled as i64) as f64 * 16.0 + 1_065_353_216.0;
        let t = if t >= 0.0 {
            if t < 2_139_095_039.0 { t } else { 2_139_095_039.0 }
        } else {
            0.0
        };
        return f32::from_bits(t as i64 as u32);
    }
    // A non-positive value is returned as it is.
    v
}

/// The exponent of the GE's lighting `pow` (`PSPLightExponent`): the top
/// four mantissa bits, truncated, saturated below 512.
fn light_exponent(e: f32) -> f32 {
    if e.is_nan() {
        return if e.is_sign_negative() { 0.0 } else { 496.0 };
    }
    if e >= 512.0 {
        return 496.0;
    }
    f32::from_bits(e.to_bits() & 0xFFF8_0000)
}

/// A colour as the GE's lighting unit expands it: `2c + 1` per channel
/// (`LightColorFactor`).
#[inline(always)]
fn factor(color: u32) -> i32x4 {
    i32x4::from_array(color.to_le_bytes().map(|c| 2 * i32::from(c) + 1))
}

/// Whether any of the first three channels of a colour factor is above
/// one, i.e. the colour is not black (`IsLargerThanHalf`).
fn lit(f: i32x4) -> bool {
    f.as_array()[..3].iter().any(|&f| f > 1)
}

/// `((2x + 1) x (2s + 1)) >> 10` for an 8-bit factor `f`
/// (`GELightColorScale`).
#[inline(always)]
fn scale(x: i32x4, f: f32) -> i32x4 {
    let s = if f > 0.0 { ((256.0 * f) as i32).min(256) } else { 0 };
    ((x + x + i32x4::splat(1)) * i32x4::splat(2 * s + 1)) >> 10
}

/// `(l x m) >> 10` of two colour factors (`GELightColorProduct`).
#[inline(always)]
fn colour_product(l: i32x4, m: i32x4) -> i32x4 {
    (l * m) >> 10
}

const DIRECTIONAL: u32 = 0;

const POWERED_DIFFUSE: u32 = 2;
const BOTH: u32 = 1;

#[derive(Clone, Copy, Default)]
struct Light {
    enabled: bool,
    directional: bool,
    spot: bool,
    powered_diffuse: bool,
    specular: bool,
    /// Whether the light's computation includes specular, as its register
    /// says: shade mapping's half vector goes by that alone.
    specular_type: bool,
    ambient: bool,
    diffuse: bool,
    position: [f32; 3],
    translated: [f32; 3],
    attenuation: [f32; 3],
    spot_direction: [f32; 3],
    spot_rsqrt: f32,
    spot_cutoff: f32,
    spot_exponent: f32,
    ambient_factor: i32x4,
    diffuse_factor: i32x4,
    specular_factor: i32x4,
}

/// One draw's lighting state (`Lighting::ComputeState`).
pub struct Lights {
    lights: [Light; 4],
    colour_for_ambient: bool,
    colour_for_diffuse: bool,
    colour_for_specular: bool,
    material_ambient: i32x4,
    material_diffuse: i32x4,
    material_specular: i32x4,
    base_ambient: i32x4,
    emissive: i32x4,
    specular_exponent: f32,
    view_direction: [f32; 3],
    world: [f32; 12],
    reverse_normal: bool,
    /// Whether any enabled light is a point or spot light, so the vertex's
    /// model position matters.
    pub uses_position: bool,
    /// Whether any enabled light needs the vertex normal.
    pub uses_normal: bool,
    /// LIGHTMODE 1 with specular: a second colour, which is
    /// added once the texture has been applied.
    pub separate_specular: bool,
}

impl Lights {
    /// This draw's lighting state, or `None` with lighting disabled unless
    /// `force`: shade mapping generates texture coordinates from the lights
    /// whether or not they light anything (`Lighting::GenerateLightST`).
    /// `has_color0` says whether the vertex format carries a colour.
    pub fn of(ge: &GeState, has_color0: bool, force: bool) -> Option<Lights> {
        if ge.used(0x17) == 0 && !force {
            return None;
        }
        let f24 = |op: u8| float24(ge.used(op));
        let mut state = Lights {
            lights: [Light::default(); 4],
            colour_for_ambient: false,
            colour_for_diffuse: false,
            colour_for_specular: false,
            material_ambient: i32x4::splat(0),
            material_diffuse: i32x4::splat(0),
            material_specular: i32x4::splat(0),
            base_ambient: factor((ge.used(0x5c) & 0xFF_FFFF) | ((ge.used(0x5d) & 255) << 24)),
            emissive: i32x4::from_array((ge.used(0x54) & 0xFF_FFFF).to_le_bytes().map(i32::from)),
            specular_exponent: 0.0,
            view_direction: [0.0, 0.0, 1.0],
            world: ge.matrices.world,
            reverse_normal: ge.used(0x51) & 1 != 0,
            uses_position: false,
            uses_normal: false,
            separate_specular: false,
        };
        // The viewer is at infinity along view space +z: the view matrix's
        // third column, normalized like the GE does (`PSPViewDirection`).
        let mut view = [ge.matrices.view[2], ge.matrices.view[5], ge.matrices.view[8]];
        let view_length2 = dot3::<Exact>(view, view);
        if normalize::<Exact>(&mut view, view_length2) == 0.0 {
            view = [0.0, 0.0, 1.0];
        }
        state.view_direction = view;

        let world_translation: [f32; 3] = core::array::from_fn(|i| truncate24(ge.matrices.world[9 + i]));
        let (mut any_ambient, mut any_diffuse, mut any_specular) = (false, false, false);
        for index in 0..4usize {
            let kind = ge.used(0x5f + index as u8);
            let light = &mut state.lights[index];
            light.enabled = ge.used(0x18 + index as u8) & 1 != 0;
            // Where a light is and which way it points, which shade mapping
            // takes whether or not the light is enabled or lights anything
            // (`GEShadeMapCoord` reads the registers).
            light.position = core::array::from_fn(|axis| f24(0x63 + 3 * index as u8 + axis as u8));
            light.directional = (kind >> 8) & 3 == DIRECTIONAL;
            light.specular_type = kind & 3 == BOTH;
            if light.directional {
                // A zero direction stays zero: no diffuse, and the half
                // vector is the eye's alone.
                let d2 = dot3::<Exact>(light.position, light.position);
                normalize::<Exact>(&mut light.position, d2);
            } else {
                light.translated = core::array::from_fn(|axis| {
                    truncate24(add(light.position[axis], f32::from_bits(world_translation[axis].to_bits() ^ 0x8000_0000)))
                });
            }
            if !light.enabled {
                continue;
            }
            let computation = kind & 3;
            light.powered_diffuse = computation == POWERED_DIFFUSE;
            light.specular = computation == BOTH;
            let base = 0x8f + 3 * index as u8;
            light.ambient_factor = factor(ge.used(base) & 0xFF_FFFF);
            light.ambient = lit(light.ambient_factor);
            any_ambient |= light.ambient;
            light.diffuse_factor = factor(ge.used(base + 1) & 0xFF_FFFF);
            light.diffuse = lit(light.diffuse_factor);
            any_diffuse |= light.diffuse;
            if light.specular {
                light.specular_factor = factor(ge.used(base + 2) & 0xFF_FFFF);
                light.specular = lit(light.specular_factor);
                any_specular |= light.specular;
            }
            if !light.specular && !light.ambient && !light.diffuse {
                light.enabled = false;
                continue;
            }
            if !light.directional {
                light.attenuation = core::array::from_fn(|axis| f24(0x7b + 3 * index as u8 + axis as u8));
                state.uses_position = true;
            }
            light.spot = (kind >> 8) & 3 >= 2;
            if light.spot {
                // The direction is not normalized: the dot with L is scaled
                // by its reciprocal length instead.
                let mut direction: [f32; 3] = core::array::from_fn(|axis| f24(0x6f + 3 * index as u8 + axis as u8));
                if direction.iter().any(|value| !value.is_finite()) {
                    // A component with exponent 255 acts as the largest
                    // value of its sign; the finite ones vanish next to it.
                    for value in direction.iter_mut() {
                        *value = if value.is_finite() {
                            0.0
                        } else if value.is_sign_negative() {
                            -1.0
                        } else {
                            1.0
                        };
                    }
                }
                light.spot_direction = direction;
                let length2 = dot3::<Exact>(direction, direction);
                light.spot_rsqrt = if length2 > 0.0 && length2.is_finite() { rsqrt(length2) } else { 0.0 };
                light.spot_cutoff = f24(0x8b + index as u8);
                if light.spot_cutoff.is_nan() && light.spot_cutoff.is_sign_negative() {
                    light.spot_cutoff = 0.0;
                }
                light.spot_exponent = light_exponent(f24(0x87 + index as u8));
                if light.spot_exponent <= 0.0 {
                    light.spot_exponent = 0.0;
                }
            }
        }

        let update = ge.used(0x53) & if has_color0 { 7 } else { 0 };
        state.colour_for_ambient = update & 1 != 0;
        state.colour_for_diffuse = update & 2 != 0;
        state.colour_for_specular = update & 4 != 0;

        if !state.colour_for_ambient {
            state.material_ambient = factor((ge.used(0x55) & 0xFF_FFFF) | ((ge.used(0x58) & 255) << 24));
            if !lit(state.material_ambient) && any_ambient {
                for light in state.lights.iter_mut() {
                    light.ambient = false;
                }
            }
        }
        if any_diffuse && !state.colour_for_diffuse {
            state.material_diffuse = factor(ge.used(0x56) & 0xFF_FFFF);
            if !lit(state.material_diffuse) {
                any_diffuse = false;
                for light in state.lights.iter_mut() {
                    light.diffuse = false;
                }
            }
        }
        if any_specular && !state.colour_for_specular {
            state.material_specular = factor(ge.used(0x57) & 0xFF_FFFF);
            if !lit(state.material_specular) {
                any_specular = false;
                for light in state.lights.iter_mut() {
                    light.specular = false;
                }
            }
        }
        if any_diffuse || any_specular {
            state.specular_exponent = light_exponent(f24(0x5b));
            if state.specular_exponent <= 0.0 {
                state.specular_exponent = 0.0;
            }
        }
        state.separate_specular = ge.used(0x5e) & 1 != 0 && any_specular;
        state.uses_normal = any_diffuse || any_specular;
        Some(state)
    }

    /// Fills in what the vertex programs read of the lights (mesh.cg, from
    /// uTurn0 on), `which` being those that shade mapping takes. Says which
    /// programs do: 1 for directional lights alone, 2 for any.
    pub fn describe(&self, out: &mut [[f32; 4]], which: [u32; 2]) -> u32 {
        let four = |v: i32x4| v.to_array().map(|v| v as f32);
        let with = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let on = |v: bool| if v { 1.0 } else { 0.0 };
        let way = if self.reverse_normal { -1.0 } else { 1.0 };
        for i in 0..3 {
            let row = [self.world[i], self.world[3 + i], self.world[6 + i]];
            out[i] = with(row.map(|v| v*way), 0.0);
            out[3 + i] = with(row, 0.0);
        }
        out[6] = four(self.emissive);
        out[6][3] = self.specular_exponent;
        out[7] = four(self.base_ambient);
        out[8] = four(self.material_ambient);
        out[9] = four(self.material_diffuse);
        out[10] = four(self.material_specular);
        out[11] = [self.colour_for_ambient, self.colour_for_diffuse, self.colour_for_specular, self.separate_specular].map(on);
        out[12] = with(self.view_direction, 0.0);
        let mut programs = 1;
        let first = |light: &Light| if light.directional { with(light.position, 0.0) } else { with(light.translated, 1.0) };
        for (light, out) in self.lights.iter().zip(out[13..37].as_chunks_mut::<6>().0) {
            // Factors of 1 add nothing.
            *out = [[0.0; 4], [0.0; 4], [0.0; 4], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]];
            if !light.enabled { continue }
            out[0] = first(light);
            if light.directional && !light.powered_diffuse {
                let mut half: [f32; 3] = core::array::from_fn(|i| light.position[i] + self.view_direction[i]);
                let length2 = dot3::<Quick>(half, half);
                if normalize::<Quick>(&mut half, length2) == 0.0 { half = [0.0, 0.0, 1.0]; }
                out[1] = with(half, 0.0);
            } else {
                programs = 2;
                out[1] = with(light.attenuation, on(light.spot));
                out[2] = with(light.spot_direction.map(|v| v*light.spot_rsqrt), light.spot_cutoff);
            }
            let colour = |used: bool, factor: i32x4, w: f32| if used { let c = four(factor); [c[0], c[1], c[2], w] } else { [1.0, 1.0, 1.0, w] };
            out[3] = colour(light.ambient, light.ambient_factor, light.spot_exponent);
            out[4] = colour(light.diffuse, light.diffuse_factor, on(light.powered_diffuse));
            out[5] = colour(light.specular, light.specular_factor, on(light.specular));
        }
        if programs == 1 { self.describe_directional(out[13..37].first_chunk_mut().unwrap()); }
        let shade = which.map(|which| &self.lights[(which & 3) as usize]);
        out[41] = first(shade[0]);
        out[42] = first(shade[1]);
        out[43] = [on(shade[0].specular_type), on(shade[1].specular_type), 0.0, 0.0];
        programs
    }

    /// The four lights at once, if all are directional (mesh.cg LIGHTS 1):
    /// their directions by coordinate, the half vectors by coordinate, the
    /// diffuse and the specular colours, and all that is ambient. What the GE
    /// cuts off each product, half a level on average, comes off once.
    fn describe_directional(&self, out: &mut [[f32; 4]; 24]) {
        let mut all = [[0.0f32; 4]; 24];
        let mut cut = 0.0;
        for c in 0..4 { all[14][c] = self.base_ambient[c] as f32*(1.0/1024.0); }
        for (i, light) in self.lights.iter().enumerate().filter(|(_, light)| light.enabled) {
            for c in 0..3 { (all[c][i], all[3 + c][i]) = (out[6*i][c], out[6*i + 1][c]); }
            if light.ambient { cut += 0.5; }
            if light.diffuse { cut += 0.25; }
            if light.specular { all[15][1] = 1.0; }
            for c in 0..3 {
                if light.ambient { all[14][c] += light.ambient_factor[c] as f32*(1.0/1024.0); }
                if light.diffuse { all[6 + i][c] = light.diffuse_factor[c] as f32*(1.0/1024.0); }
                if light.specular { all[10 + i][c] = light.specular_factor[c] as f32*(1.0/1024.0); }
            }
        }
        all[15][0] = -cut;
        *out = all;
    }

    /// The vector from a vertex to a point or spot light as the GE forms it
    /// (`GELightVector`): the translated light position minus the model
    /// position through the world matrix, summed like a matrix row. No
    /// world-space position is formed.
    fn light_vector<A: Arithmetic>(&self, light: &Light, model: [f32; 3]) -> [f32; 3] {
        let negate = |value: f32| f32::from_bits(value.to_bits() ^ 0x8000_0000);
        core::array::from_fn(|i| {
            A::sum([
                (A::cut(model[0]), negate(self.world[i])),
                (A::cut(model[1]), negate(self.world[3 + i])),
                (A::cut(model[2]), negate(self.world[6 + i])),
                (1.0, light.translated[i]),
            ])
        })
    }

    /// The vertex normal through the world matrix, left unnormalized, and
    /// the GE's reciprocal of its length (`TransformUnit::ReadVertex`).
    fn world_normal<A: Arithmetic>(&self, normal: [f32; 3]) -> ([f32; 3], f32) {
        let normal = if self.reverse_normal {
            normal.map(|value| f32::from_bits(value.to_bits() ^ 0x8000_0000))
        } else {
            normal
        };
        let mut world: [f32; 3] = core::array::from_fn(|i| {
            A::sum([
                (A::cut(normal[0]), self.world[i]),
                (A::cut(normal[1]), self.world[3 + i]),
                (A::cut(normal[2]), self.world[6 + i]),
            ])
        });
        let length2 = dot3::<A>(world, world);
        if length2 > 0.0 && length2.is_finite() {
            (world, A::rsqrt(length2))
        } else {
            if length2 != 0.0 {
                world = [0.0, 0.0, 1.0];
            }
            (world, 1.0)
        }
    }

    /// The texture coordinates shade mapping generates, one from each of
    /// the two lights `which` names: the cosine between the light and the
    /// vertex's normal, moved into 0..1 (`Lighting::GenerateLightST` and
    /// `GEShadeMapCoord`). Lighting need not be enabled.
    pub fn shade_map<A: Arithmetic>(&self, which: [u32; 2], model: [f32; 3], normal: [f32; 3]) -> [f32; 2] {
        let (world, world_rsqrt) = self.world_normal::<A>(normal);
        which.map(|which| {
            let light = &self.lights[(which & 3) as usize];
            let mut vector = if light.directional {
                light.position
            } else {
                self.light_vector::<A>(light, model)
            };
            let length2 = dot3::<A>(vector, vector);
            normalize::<A>(&mut vector, length2);
            if light.specular_type {
                vector = core::array::from_fn(|i| {
                    A::sum([(1.0, vector[i]), (1.0, self.view_direction[i])])
                });
                let length2 = dot3::<A>(vector, vector);
                normalize::<A>(&mut vector, length2);
            }
            A::sum([(1.0, normal_dot::<A>(vector, world, world_rsqrt)), (1.0, 1.0)]) * 0.5
        })
    }

    /// The lit colour of a vertex: its own `colour` (`None`: the format
    /// carries none), its skinned model position and its skinned normal
    /// (`Lighting::Process`).
    pub fn color<A: Arithmetic>(&self, colour: Option<u32>, model: [f32; 3], normal: [f32; 3]) -> (u32, u32) {
        let vertex = factor(colour.unwrap_or(0));
        let (world_normal, normal_rsqrt) = if self.uses_normal { self.world_normal::<A>(normal) } else { ([0.0; 3], 1.0) };
        let material_ambient = if self.colour_for_ambient { vertex } else { self.material_ambient };
        let ambient = colour_product(material_ambient, self.base_ambient);
        let mut final_colour = self.emissive + ambient;
        let mut specular_colour = i32x4::splat(0);

        for light in &self.lights {
            if !light.enabled {
                continue;
            }
            let mut l = light.position;
            let mut attenuation = 1.0f32;
            let mut spot = 1.0f32;
            if !light.directional {
                l = self.light_vector::<A>(light, model);
                // The quadratic term takes the squared length from the
                // normalization, not d x d.
                let d2 = dot3::<A>(l, l);
                let d = normalize::<A>(&mut l, d2);

                if d == 0.0 {
                    l = [0.0, 0.0, 1.0];
                }
                let den = dot3::<A>(light.attenuation, [1.0, d, d2]);
                attenuation = if den > 0.0 { A::recip(den) } else { 0.0 };
                if !(attenuation > 0.0) {
                    attenuation = 0.0;
                } else if attenuation > 1.0 {
                    attenuation = 1.0;
                }
            }
            if light.spot {
                let mut raw = A::times(dot3::<A>(light.spot_direction, l), light.spot_rsqrt);
                if raw.is_nan() {
                    raw = if raw.is_sign_negative() { 0.0 } else { 1.0 };
                }
                if raw >= light.spot_cutoff {
                    spot = A::pow(raw, light.spot_exponent);
                    if spot.is_nan() {
                        spot = 0.0;
                    }
                } else {
                    spot = 0.0;
                }
            }
            let scale_att_spot = |mut c: i32x4| {
                if attenuation < 1.0 {
                    c = scale(c, attenuation);
                }
                if spot < 1.0 {
                    c = scale(c, spot);
                }
                c
            };
            if light.ambient {
                final_colour += scale_att_spot(colour_product(light.ambient_factor, material_ambient));
            }
            let mut diffuse_factor = 0.0f32;
            if light.diffuse || light.specular {
                diffuse_factor = normal_dot::<A>(l, world_normal, normal_rsqrt);
                if light.powered_diffuse {
                    diffuse_factor = A::pow(diffuse_factor, self.specular_exponent);
                }
            }
            if light.diffuse {
                let material = if self.colour_for_diffuse { vertex } else { self.material_diffuse };
                final_colour += scale_att_spot(scale(colour_product(light.diffuse_factor, material), diffuse_factor));
            }
            if light.specular && diffuse_factor >= 0.0 {
                let mut half: [f32; 3] = core::array::from_fn(|i| A::cut(A::add(l[i], self.view_direction[i])));
                let half_length2 = dot3::<A>(half, half);
                if normalize::<A>(&mut half, half_length2) == 0.0 {
                    half = [0.0, 0.0, 1.0];
                }
                let specular = A::pow(normal_dot::<A>(half, world_normal, normal_rsqrt), self.specular_exponent);
                if specular > 0.0 {
                    let material = if self.colour_for_specular { vertex } else { self.material_specular };
                    specular_colour += scale_att_spot(scale(colour_product(light.specular_factor, material), specular));
                }
            }
        }
        if !self.separate_specular {
            final_colour += specular_colour * i32x4::from_array([1, 1, 1, 0]);
        }
        let pack = |c: i32x4| u32::from_le_bytes(c.simd_clamp(i32x4::splat(0), i32x4::splat(255)).to_array().map(|c| c as u8));
        (pack(final_colour), if self.separate_specular { pack(specular_colour) & 0xFF_FFFF } else { 0 })
    }
}

/// One term more of a sum the GE runs through its adder: `a` times `b`, as
/// its 24-bit floats hold that.
pub fn add_product(sum: f32, a: f32, b: f32) -> f32 {
    let term = product_to_f24(f64::from(truncate24(a)) * f64::from(truncate24(b)));
    truncate24(add(sum, term))
}

/// `v`, a position or (`translate` false) a normal, through the bones its
/// weights name, the way a PSP adds it up (PPSSPP `ApplyGESkinning`, from
/// gpu/probe exp68, exp70, exp71): each bone's entries times its weight, and
/// one sum through all the bones, of the translation and then x, y and z.
pub fn skin(ge: &GeState, weights: &[f32], v: [f32; 3], translate: bool) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for (index, &weight) in weights.iter().enumerate() {
        if truncate24(weight) == 0.0 {
            continue;
        }
        let bone = ge.matrices.bone(index);
        for (row, sum) in out.iter_mut().enumerate() {
            let entry = |column: usize| add_product(0.0, weight, bone[3*column + row]);
            if translate {
                *sum = add_product(*sum, 1.0, entry(3));
            }
            for column in 0..3 {
                *sum = add_product(*sum, v[column], entry(column));
            }
        }
    }
    out
}

/// `GERsqrt`'s segments: start in units of 2^-16 and slope per step of the
/// low eight mantissa bits, indexed by the exponent's parity (even stores
/// 1 / sqrt(1.i), odd 1 / sqrt(2 x 1.i)).
const RSQRT: [[(i32, i32); 128]; 2] = [
    [
        (131072, -127), (130562, -125), (130059, -124), (129562, -122), (129070, -121), (128584, -120), (128103, -118), (127628, -117),
        (127158, -116), (126693, -114), (126233, -113), (125778, -112), (125328, -111), (124883, -110), (124443, -108), (124007, -107),
        (123575, -106), (123149, -105), (122726, -104), (122308, -103), (121894, -102), (121484, -101), (121079, -100), (120677, -99),
        (120279, -98), (119886, -97), (119496, -96), (119110, -95), (118727, -94), (118349, -93), (117974, -92), (117602, -92),
        (117234, -91), (116869, -90), (116508, -89), (116150, -88), (115795, -87), (115444, -87), (115096, -86), (114751, -85),
        (114409, -84), (114070, -83), (113734, -83), (113400, -82), (113070, -81), (112743, -81), (112419, -80), (112097, -79),
        (111778, -79), (111462, -78), (111148, -77), (110837, -77), (110529, -76), (110223, -75), (109920, -75), (109619, -74),
        (109321, -73), (109025, -73), (108732, -72), (108441, -72), (108152, -71), (107865, -71), (107581, -70), (107299, -69),
        (107019, -69), (106742, -68), (106466, -68), (106193, -67), (105922, -67), (105652, -66), (105385, -66), (105120, -65),
        (104857, -65), (104596, -64), (104337, -64), (104079, -63), (103824, -63), (103570, -62), (103319, -62), (103069, -62),
        (102821, -61), (102575, -61), (102330, -60), (102087, -60), (101846, -59), (101607, -59), (101369, -59), (101133, -58),
        (100899, -58), (100666, -57), (100435, -57), (100205, -56), (99977, -56), (99751, -56), (99526, -55), (99303, -55),
        (99081, -55), (98860, -54), (98641, -54), (98424, -54), (98208, -53), (97993, -53), (97780, -52), (97568, -52),
        (97357, -52), (97148, -51), (96940, -51), (96734, -51), (96529, -50), (96325, -50), (96122, -50), (95921, -50),
        (95721, -49), (95522, -49), (95325, -49), (95128, -48), (94933, -48), (94739, -48), (94546, -47), (94355, -47),
        (94164, -47), (93975, -47), (93787, -46), (93600, -46), (93414, -46), (93229, -45), (93046, -45), (92863, -45),
    ],
    [
        (92681, -89), (92321, -88), (91966, -87), (91614, -86), (91266, -85), (90923, -84), (90583, -84), (90247, -83),
        (89914, -82), (89585, -81), (89260, -80), (88939, -79), (88620, -78), (88306, -77), (87994, -77), (87686, -76),
        (87381, -75), (87079, -74), (86780, -73), (86485, -73), (86192, -72), (85902, -71), (85615, -70), (85331, -70),
        (85050, -69), (84772, -68), (84496, -68), (84223, -67), (83953, -66), (83685, -66), (83420, -65), (83157, -65),
        (82897, -64), (82639, -63), (82383, -63), (82130, -62), (81880, -62), (81631, -61), (81385, -61), (81141, -60),
        (80899, -59), (80659, -59), (80422, -58), (80186, -58), (79953, -57), (79721, -57), (79492, -56), (79264, -56),
        (79039, -55), (78815, -55), (78594, -54), (78374, -54), (78156, -54), (77940, -53), (77725, -53), (77512, -52),
        (77302, -52), (77092, -51), (76885, -51), (76679, -51), (76475, -50), (76272, -50), (76071, -49), (75872, -49),
        (75674, -49), (75478, -48), (75283, -48), (75090, -47), (74898, -47), (74707, -47), (74519, -46), (74331, -46),
        (74145, -46), (73960, -45), (73777, -45), (73595, -45), (73415, -44), (73235, -44), (73057, -44), (72881, -43),
        (72705, -43), (72531, -43), (72358, -42), (72186, -42), (72016, -42), (71847, -42), (71679, -41), (71512, -41),
        (71346, -41), (71181, -40), (71018, -40), (70856, -40), (70694, -40), (70534, -39), (70375, -39), (70217, -39),
        (70060, -38), (69905, -38), (69750, -38), (69596, -38), (69443, -37), (69291, -37), (69141, -37), (68991, -37),
        (68842, -36), (68694, -36), (68547, -36), (68401, -36), (68256, -36), (68112, -35), (67969, -35), (67826, -35),
        (67685, -35), (67544, -34), (67405, -34), (67266, -34), (67128, -34), (66991, -34), (66854, -33), (66719, -33),
        (66584, -33), (66450, -33), (66317, -33), (66185, -32), (66054, -32), (65923, -32), (65793, -32), (65664, -32),
    ],
];

#[cfg(test)]
mod tests {
    use super::*;
    use nativeres_core::command::Command;

    /// The quick mode's lights are the GE's within a few of 255 levels.
    #[test]
    fn quick_lights_are_close_to_the_ge_s() {
        let mut seed = 11u32;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed };
        let (mut most, mut sum, mut n) = (0, 0, 0);
        for _ in 0..2_000 {
            let mut ge = GeState::new();
            let mut set = |op: u32, data: u32| { ge.set_register(Command(op << 24 | data & 0xff_ffff)); };
            let mut some = |size: f32| ((next() >> 8) as f32 / (1 << 23) as f32 - 1.0) * size;
            let float = |v: f32| v.to_bits() >> 8;
            set(0x17, 1);
            for i in 0..4 {
                let of = |v: f32, count: u32| (v.abs() * count as f32) as u32;
                set(0x18 + i, of(some(1.0), 3).min(1));
                set(0x5f + i, of(some(1.0), 3) << 8 | of(some(1.0), 3));
                for axis in 0..3 { set(0x63 + 3*i + axis, float(some(5.0))); set(0x6f + 3*i + axis, float(some(1.0))); }
                set(0x7b + 3*i, float(1.0)); set(0x7c + 3*i, float(some(0.2).abs())); set(0x7d + 3*i, float(some(0.05).abs()));
                set(0x87 + i, float(some(8.0).abs())); set(0x8b + i, float(-1.0));
                for part in 0..3 { set(0x8f + 3*i + part, of(some(1.0), 0xff_ffff)); }
            }
            set(0x5b, float(some(20.0).abs()));
            for op in 0x54..=0x57 { set(op, 0xc0_ffe0); }
            set(0x3a, 0);
            for i in 0..12 { set(0x3b, float(some(if i < 9 { 1.0 } else { 5.0 }))); }
            set(0x3c, 0);
            for i in 0..12 { set(0x3d, float(if i % 4 == 0 && i < 9 { 1.0 } else { 0.0 })); }
            let lights = Lights::of(&ge, false, false).unwrap();
            for _ in 0..10 {
                let (model, normal) = ([some(4.0), some(4.0), some(4.0)], [some(1.0), some(1.0), some(1.0)]);
                let (exact, quick) = (lights.color::<Exact>(None, model, normal).0, lights.color::<Quick>(None, model, normal).0);
                for (a, b) in exact.to_le_bytes().into_iter().zip(quick.to_le_bytes()) {
                    most = most.max(a.abs_diff(b)); sum += u32::from(a.abs_diff(b)); n += 1;
                }
            }
        }
        assert!(most <= 6 && sum < n/4, "most {most}, {sum} levels in {n}");
    }
}
