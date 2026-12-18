// SPDX-License-Identifier: GPL-3.0-or-later
//! The GE's near-plane clipping, in its own arithmetic.
//!
//! Translated from PPSSPP's `GPU/Software/Clipper.cpp`,
//! `GPU/Software/TransformUnit.{h,cpp}` (Copyright 2013- PPSSPP Project,
//! GPL-2.0-or-later), distributed here under GPL-3.0-or-later. The new
//! corner's parameter is `d_in / (d_in - d_out)` with `d = z + w` through
//! the GE's adder and reciprocal; positions and texture coordinates
//! interpolate as float24s, colour and fog with the parameter rounded to
//! 1/256.

use nativeres_core::ge_math::{add, product_to_f24, recip, truncate24};
use nativeres_core::near_cut::Viewport;
use nativeres_core::transform::ClipVertex;

/// A clip-space corner and the third texture coordinate a projective texgen
/// gives it, which the GE divides the other two by per pixel, with its second
/// colour.
#[derive(Clone,Copy,Default)]
pub struct Corner { pub v: ClipVertex, pub q: f32, pub specular: u32 }

impl Corner {
    /// The planes the corner is past, a bit each: the GE compares the
    /// coordinates with w as they are (`OutsideMask`), and draws nothing of
    /// a primitive whose corners are all past the same one.
    pub fn outside(&self) -> u32 {
        let ClipVertex { x, y, z, w, .. } = self.v;
        [x > w, -x > w, y > w, -y > w, z > w, -z > w].into_iter().enumerate()
            .fold(0, |mask, (i, past)| mask | (past as u32) << i)
    }
}

/// The part of a line before the near plane, if it has one
/// (`ProcessLine`).
pub fn cut_line(a: &Corner, b: &Corner) -> Option<(Corner, Corner)> {
    match (a.v.visible(), b.v.visible()) {
        (true, true) => Some((*a, *b)),
        (true, false) => Some((*a, near_point(a, b))),
        (false, true) => Some((near_point(b, a), *b)),
        (false, false) => None,
    }
}

/// Where the edge from `inside` to `outside` crosses the near plane
/// (`TransformUnit::NearPlaneT`).
fn near_t(inside: &ClipVertex, outside: &ClipVertex) -> f32 {
    let d_in = add(inside.z, inside.w);
    let d_out = add(outside.z, outside.w);
    let den = truncate24(add(d_in, -d_out));
    product_to_f24(f64::from(truncate24(d_in)) * f64::from(recip(den)))
}

/// The corner at that crossing (`nearPoint` in `ProcessTriangle`).
fn near_point(inside: &Corner, outside: &Corner) -> Corner {
    let (iq, oq) = (inside.q, outside.q);
    let specular = (inside.specular, outside.specular);
    let (inside, outside) = (&inside.v, &outside.v);
    let t = near_t(inside, outside);
    let f24 = |a: f32, b: f32| {
        let delta = truncate24(add(b, -a));
        truncate24(add(product_to_f24(f64::from(t) * f64::from(delta)), a))
    };
    let steps = (t * 256.0 + 0.5) as i32;
    let mix8 = |a: u32, b: u32| {
        let channel = |shift: u32| {
            let (from, to) = (((a >> shift) & 255) as i32, ((b >> shift) & 255) as i32);
            (((from * (256 - steps) + to * steps) / 256).clamp(0, 255) as u32) << shift
        };
        channel(0) | channel(8) | channel(16) | channel(24)
    };
    let eighth = |value: f32| (value * 256.0) as i32;
    Corner { q: f24(iq, oq), specular: mix8(specular.0, specular.1), v: ClipVertex {
        x: f24(inside.x, outside.x),
        y: f24(inside.y, outside.y),
        z: f24(inside.z, outside.z),
        w: f24(inside.w, outside.w),
        u: f24(inside.u, outside.u),
        v: f24(inside.v, outside.v),
        color: mix8(inside.color, outside.color),
        fog: ((eighth(inside.fog) * (256 - steps) + eighth(outside.fog) * steps) >> 8) as f32 * (1.0 / 256.0),
    } }
}

/// The triangles the GE draws of `triangle` with depth clip on: none when a
/// piece's corner leaves the GE's screen range, the corners as they are
/// when none is past the near plane, else one or two pieces. Returns how
/// many corners were written (0, 3 or 6).
///
/// With one corner outside, the quad is split from the corner *before* it
/// in the submitted order, which is what the GE does.
pub fn cut(triangle: &[Corner; 3], viewport: &Viewport, out: &mut [Corner; 6]) -> usize {
    let outside = triangle.each_ref().map(|corner| corner.v.z < -corner.v.w);
    let count = outside.iter().filter(|&&out| out).count();
    let in_range = |corner: &Corner| viewport.in_range(&corner.v);
    if count == 0 {
        if triangle.iter().any(|corner| !in_range(corner)) {
            return 0;
        }
        out[..3].copy_from_slice(triangle);
        return 3;
    }
    if count == 3 {
        return 0;
    }
    let mut corners = 0;
    let mut piece = |a: &Corner, b: &Corner, c: &Corner| {
        if [a, b, c].into_iter().all(&in_range) {
            for corner in [a, b, c] {
                out[corners] = *corner;
                corners += 1;
            }
        }
    };
    if count == 1 {
        let o = outside.iter().position(|&out| out).unwrap_or(0);
        let (p, n) = ((o + 2) % 3, (o + 1) % 3);
        let a = near_point(&triangle[p], &triangle[o]);
        let b = near_point(&triangle[n], &triangle[o]);
        piece(&triangle[p], &a, &b);
        piece(&triangle[p], &b, &triangle[n]);
    } else {
        let i = outside.iter().position(|&out| !out).unwrap_or(0);
        let (n, p) = ((i + 1) % 3, (i + 2) % 3);
        let a = near_point(&triangle[i], &triangle[n]);
        let b = near_point(&triangle[i], &triangle[p]);
        piece(&triangle[i], &a, &b);
    }
    corners
}
