// SPDX-License-Identifier: GPL-3.0-or-later
//! Through triangles with integer positions and a material colour. Reuse the
//! plain mesh shader with w=1 and integer screen/depth rows. The renderer's
//! ordinary mesh gate still excludes framebuffer feedback that can alias or
//! escape the sampled surface. Only full, clamped, linear framebuffer
//! textures use this path; the fragment program sees the same UV scale.

use nativeres_core::ge_state::GeState;
use crate::{gesimd::Place, mesh::{self, Verdict}, Packing, Scratch, UsedBits};

pub(super) fn judge(s: &mut Scratch, n: usize, ge: &GeState) -> Result<(), i32> {
    let f = ge.vertex_format();
    // UV16 | XYZ16 | THROUGH, allowing the GE's index field. No flat vertex
    // colour, weights, fog or texgen to reproduce in through mode.
    let size = ge.used(0xb8);
    if f.0 & !0x1800 != 0x800102 || size & 15 > 9 || size >> 8 > 9
        || ge.used(0xc7) & 0x101 != 0x101 || ge.used(0xc6) & 0x107 != 0x101
        // The two-sided blended feedback replay was not repeatable, even on
        // the baseline. Leave that class on the CPU until it can be verified.
        || ge.is_blend_enabled() && ge.used(0x1d) == 0 {
        return Ok(())
    }
    let layout = ge.vertex_layout();
    let stride = layout.size as usize;
    let packed = s.packed.room(Packing::ROOM).ok_or(-6)?;
    for part in s.parts[..n].iter_mut().filter(|part| part.vertices != 0) {
        let start = part.first as usize * stride;
        let end = start + part.vertices as usize * stride;
        let positions = packed[start..end].chunks_exact(stride).map(|v| {
            let p = layout.position_offset as usize;
            [u16::from_le_bytes([v[p], v[p+1]]), u16::from_le_bytes([v[p+2], v[p+3]])]
        });
        part.verdict = bounds(positions);
    }
    Ok(())
}

fn bounds(xy: impl Iterator<Item = [u16; 2]>) -> Verdict {
    let (mut lo, mut hi) = ([u16::MAX; 2], [0; 2]);
    for [x, y] in xy {
        // Signed negative coordinates can't use the unsigned GXM attribute.
        // Avoid oversized primitives as well; leave their handling alone.
        if x > 1024 || y > 1024 { return Verdict::Unsure }
        lo = [lo[0].min(x), lo[1].min(y)];
        hi = [hi[0].max(x), hi[1].max(y)];
    }
    if lo[0] == hi[0] || lo[1] == hi[1] { return Verdict::Unsure }
    Verdict::Inside([lo[0], lo[1], hi[0], hi[1]].map(f32::from))
}

pub(super) fn describe(ge: &GeState, vertices: &[u8], texture: [u32; 2], shift: [f32; 2], out: &mut mesh::Uniforms) -> mesh::Mesh {
    let place = Place([[16.0, 0.0, 0.0, -16.0*shift[0]], [0.0, 16.0, 0.0, 16.0*shift[1]],
        [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let f = ge.vertex_format();
    let mut m = mesh::describe(ge, f, ge.vertex_layout(), &mesh::Setup {
        place: &place, uv_scale: [1.0; 2], uv_off: [0.0; 2], material: ge.material_color(),
        fog: None, lights: None, lit: false, texgen: 0, source: 0, projective: false,
        which: [0; 2], texcoord: [0.0; 2], normal: [0.0; 3], zero_normal: 0.0,
        cull: if ge.used(0x1d) != 0 { 1 + u32::from(ge.used(0x9b) != 0) } else { 0 },
    }, out);
    // The usual 3D format scales do not apply; through UV units are texels.
    out[4][3] = 1.0;
    out[8] = [1.0/texture[0] as f32, 1.0/texture[1] as f32, 0.0, 0.0];
    (m.vertices, m.bytes) = (vertices.as_ptr(), vertices.len() as u32);
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativeres_core::command::Command;

    #[test]
    fn integer_through_coordinates_and_unsigned_whole_depth() {
        let mut ge = GeState::default();
        ge.set_register(Command(0x12800102));
        let mut uniforms = [[0.0; 4]; mesh::VECTORS];
        let mut vertices = [0u8; 10];
        let layout = ge.vertex_layout();
        for (off, value) in [(0, 511u16), (2, 31), (4, 480), (6, 272), (8, 65535)] {
            vertices[off..off+2].copy_from_slice(&value.to_le_bytes());
        }
        let m = describe(&ge, &vertices, [512, 64], [0.0; 2], &mut uniforms);
        let raw = |offset: usize| f32::from(u16::from_le_bytes(vertices[offset..offset+2].try_into().unwrap()));
        let xyz = [0, 2, 4].map(|off| raw(layout.position_offset as usize + off));
        let at = Place(uniforms[..4].try_into().unwrap()).at(xyz).unwrap();
        assert_eq!(at, [480.0, 272.0, 65535.0/65536.0]);
        assert_eq!(m.position, 4);
        assert_eq!(m.stride, 10);
        assert_eq!([raw(0)*uniforms[8][0], raw(2)*uniforms[8][1]], [511.0/512.0, 31.0/64.0]);
    }

    #[test]
    fn negative_and_oversized_positions_stay_on_cpu() {
        assert_eq!(bounds([[1, 2], [3, 4], [3, 2]].into_iter()), Verdict::Inside([1.0, 2.0, 3.0, 4.0]));
        for x in [1025, (-1i16) as u16] {
            assert_eq!(bounds([[1, 2], [3, 4], [x, 2]].into_iter()), Verdict::Unsure);
        }
    }
}
