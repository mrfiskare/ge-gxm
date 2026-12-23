//! Draws prepared before. A game sets the same few states again and again: of
//! a frame's meshes, half to four fifths have the state of an earlier one, and
//! nearly all that of one in the frame before. What the registers alone decide
//! of a draw is kept here and worked out once; where it is, what it is lit by
//! and what it reaches is each draw's own.
// SPDX-License-Identifier: GPL-3.0-or-later
use nativeres_core::{ge_state::GeState, vertex::VertexFormat};
use crate::{gelight::Lights, gesimd, kept::{self, Digest}, malloc, free, mesh, Raster, Surface, tally::Tally};

/// What the registers say of a mesh's uniforms.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Fixed {
    pub scale: [f32; 3], pub centre: [f32; 3], pub off: [f32; 2],
    pub uv_scale: [f32; 2], pub uv_off: [f32; 2], pub material: u32,
    /// The fog's end and slope.
    pub fog: Option<(f32, f32)>,
    pub lit: bool, pub texgen: u32, pub source: u32, pub projective: bool, pub which: [u32; 2], pub cull: u32,
}
impl Fixed {
    /// `carried`: the coordinates and the normal of a format without, and what
    /// a normal of zeros counts as.
    pub fn describe(&self, ge: &GeState, f: VertexFormat, place: &gesimd::Place, view_world: &[f32; 16], lights: Option<&Lights>,
        carried: ([f32; 2], [f32; 3], f32), vertices: &[u8], out: &mut mesh::Uniforms) -> mesh::Mesh {
        mesh::Mesh { vertices: vertices.as_ptr(), bytes: vertices.len() as u32, ..mesh::describe(ge, f, ge.vertex_layout(), &mesh::Setup {
            place, uv_scale: self.uv_scale, uv_off: self.uv_off, material: self.material,
            fog: self.fog.map(|(end, slope)| (view_world, end, slope)), lights, lit: self.lit,
            texgen: self.texgen, source: self.source, projective: self.projective, which: self.which,
            texcoord: carried.0, normal: carried.1, zero_normal: carried.2, cull: self.cull }, out) }
    }
}

/// What an alpha test and the blending come to where all of a draw is opaque.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Mixes {
    /// The test, as `Raster::pixel[13]` has it, and whether to blend, the
    /// source by its own alpha or some other way.
    pub test: [f32; 4], pub blend: bool, pub normal: bool,
}
impl Mixes {
    /// Many games leave both on for what is opaque. Without them the GPU
    /// shades only what stays in sight.
    pub fn settle(&self, raster: &mut Raster, opaque: bool) {
        let kept = self.test[3];
        let passes = (kept - self.test[0])*(self.test[1] - kept)*self.test[2] >= 0.0;
        raster.pixel[13] = if opaque && passes { [-0.5,255.5,1.0,255.0] } else { self.test };
        raster.pixel[4][3] = (self.blend && !(opaque && self.normal)) as u32 as f32;
    }
}

pub(crate) struct Prepared {
    key: Digest,
    /// The registers it was made from, all that `ASKED` names.
    registers: [u32; ASKED_WORDS],
    /// The buffer to ask for, and whether with its depth.
    pub want: Surface, pub deep: bool,
    pub fixed: Fixed,
    /// Which texture of `Textures::kept`, for a draw with one.
    pub texture: Option<usize>,
    /// Where that asks, and whether the texture's part of it is opaque, and
    /// nothing else has a say.
    pub mixes: Option<(Mixes, bool, bool)>,
    /// As it went to the backend, but for the mesh and the primitive's number,
    /// and without a pointer to anything.
    pub raster: Raster,
}

const COUNT: usize = 96;
/// None until there is one to keep, or without the memory.
pub(crate) struct Store { all: *mut Prepared, keys: [Digest; COUNT], pub tally: Tally,
    /// Whether the next one to be kept is there already, and to be compared.
    pub checking: bool }
/// The registers a draw may ask for: not where its vertices are, nor what a
/// matrix's or a palette's loading leaves behind.
const ASKED: [core::ops::Range<usize>; 7] = [0x12..0x13, 0x15..0x2a, 0x2c..0x3a, 0x42..0xb0, 0xb8..0xc4, 0xc5..0xcb, 0xcd..0xea];
const ASKED_WORDS: usize = {
    let (mut i, mut n) = (0, 0);
    while i < ASKED.len() { n += ASKED[i].end - ASKED[i].start; i += 1; }
    n
};
impl Store {
    pub const fn new() -> Self { Self { all: core::ptr::null_mut(), keys: [[0; 4]; COUNT], tally: Tally::NONE, checking: false } }
    /// Names a state: `others` is what else decides, beside the registers and
    /// the palette.
    pub fn key(ge: &GeState, palette: Digest, others: u32) -> Digest {
        let registers = ge.registers();
        let sums = ASKED.into_iter().fold(palette, |sums, range| kept::digest_words(sums, &registers[range]));
        let mut sums = kept::digest_words(sums, &[others; 4]);
        // (No draw is named by the zeros of an empty place.)
        sums[0] |= 1;
        sums
    }
    fn at(key: &Digest) -> usize {
        let all = key[0].rotate_left(5) ^ key[1].rotate_left(11) ^ key[2].rotate_left(17) ^ key[3];
        (all ^ all >> 16) as usize % COUNT
    }
    /// One of the same name and of the very same registers.
    pub fn find(&mut self, key: &Digest, ge: &GeState) -> Option<&mut Prepared> {
        let at = Self::at(key);
        if self.keys[at] != *key { return None }
        let one = unsafe { &mut *self.all.add(at) };
        let (mut from, registers) = (0, ge.registers());
        for range in ASKED {
            let n = range.len();
            if one.registers[from..from + n] != registers[range] { return None }
            from += n;
        }
        Some(one)
    }
    pub fn keep(&mut self, one: Prepared) {
        if self.all.is_null() {
            self.all = unsafe { malloc(COUNT*core::mem::size_of::<Prepared>()) }.cast();
            if self.all.is_null() { return }
        }
        let at = Self::at(&one.key);
        if core::mem::take(&mut self.checking) && self.keys[at] == one.key { self.tally.checked(unsafe { (*self.all.add(at)).agrees(&one) }); }
        self.keys[at] = one.key;
        unsafe { self.all.add(at).write(one); }
    }
    pub fn clear(&mut self) { self.keys = [[0; 4]; COUNT]; }
}
impl Prepared {
    pub fn new(key: Digest, ge: &GeState, want: Surface, deep: bool, fixed: Fixed, texture: Option<usize>, mixes: Option<(Mixes, bool, bool)>, raster: &Raster) -> Self {
        let mut registers = [0; ASKED_WORDS];
        for (to, from) in registers.iter_mut().zip(ASKED.into_iter().flatten()) { *to = ge.registers()[from]; }
        let mut raster = *raster;
        raster.lent_no_more();
        Self { key, registers, want, deep, fixed, texture, mixes, raster }
    }
    /// Whether another of the same name comes to the same, but for what each
    /// draw has of its own.
    fn agrees(&self, other: &Self) -> bool {
        let raster = |one: &Self| {
            let mut raster = one.raster;
            raster.primitive = 0;
            if let Some((mixes, _, _)) = &one.mixes { mixes.settle(&mut raster, false); }
            raster
        };
        (self.registers, self.want, self.deep, self.fixed, self.texture, self.mixes) == (other.registers, other.want, other.deep, other.fixed, other.texture, other.mixes)
            // (One with a number that is none equals nothing.)
            && (raster(self) == raster(other) || raster(other) != raster(other))
    }
}
impl Drop for Store { fn drop(&mut self) { unsafe { free(self.all.cast()); } } }
