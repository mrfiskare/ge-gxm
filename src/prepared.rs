//! Draws prepared before. A game sets the same few states again and again: of
//! a frame's meshes, half to four fifths have the state of an earlier one, and
//! nearly all that of one in the frame before. What the registers alone decide
//! of a draw is kept here and worked out once; where it is, what it is lit by
//! and what it reaches is each draw's own.
// SPDX-License-Identifier: GPL-3.0-or-later
use core::simd::{num::SimdUint, u32x4};
use nativeres_core::{ge_state::{float24, GeState}, vertex::VertexFormat};
use crate::{gelight::Lights, Derived, gesimd, kept::Digest, malloc, free, mesh, Raster, Surface, UsedBits, tally::Tally};

/// What the registers say of a mesh's uniforms.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Fixed {
    /// The fog's end and slope.
    pub fog: Option<(f32, f32)>,
    pub lit: bool, pub texgen: u32, pub source: u32, pub projective: bool, pub which: [u32; 2], pub cull: u32,
}
impl Fixed {
    /// `shift`: what is taken off x and y beside the screen's offset, in pixels.
    /// `carried`: the coordinates and the normal of a format without, and what
    /// a normal of zeros counts as.
    pub fn describe(&self, ge: &GeState, f: VertexFormat, derived: &Derived, shift: [f32; 2], lights: Option<&Lights>,
        carried: ([f32; 2], [f32; 3], f32), vertices: &[u8], out: &mut mesh::Uniforms) -> mesh::Mesh {
        // What games change from one draw to the next as a matter of course, and
        // nothing else depends on.
        let three = |first: u8| [0, 1, 2].map(|i| float24(ge.used(first + i)));
        let two = |first: u8| [0, 1].map(|i| float24(ge.used(first + i)));
        let off = [ge.used(0x4c) as f32 + shift[0]*16.0, ge.used(0x4d) as f32 - shift[1]*16.0];
        let place = &gesimd::Place::of(&derived.combined, three(0x42), three(0x45), off);
        mesh::Mesh { vertices: vertices.as_ptr(), bytes: vertices.len() as u32, ..mesh::describe(ge, f, ge.vertex_layout(), &mesh::Setup {
            place, uv_scale: two(0x48), uv_off: two(0x4a), material: ge.material_color(),
            fog: self.fog.map(|(end, slope)| (&derived.view_world, end, slope)), lights, lit: self.lit,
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
    key: Key,
    /// The registers it was made from, and zeros for those `ASKED` leaves out.
    /// (`malloc` aligns no vectors.)
    registers: [[u32; 4]; ASKED_BLOCKS],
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

/// Names a state: the palette and what else decides, beside the registers, and
/// a quick sum of these. The sum only says where to look: what is found there
/// has its registers compared, every one.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Key { palette: Digest, others: u32, sum: u32 }
impl Key {
    const NONE: Self = Self { palette: [0; 4], others: 0, sum: 0 };
    pub fn new(ge: &GeState, palette: Digest, others: u32) -> Self {
        // The second sum tells where a word is.
        let (mut words, mut places) = (u32x4::from_array(palette), u32x4::splat(others));
        for asked in asked(ge) { words += asked; places += words; }
        let sums = words*u32x4::splat(0x9e37_79b1) ^ places;
        let sum = (sums*u32x4::from_array([0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f, 0x1656_67b1])).reduce_xor();
        // (No draw is named like an empty place.)
        Self { palette, others, sum: sum | 1 }
    }
    /// The first of the places it may be at.
    fn places(&self) -> usize { (self.sum >> 16) as usize % (COUNT/WAYS)*WAYS }
}

const COUNT: usize = 256;
/// How many places each may be at.
const WAYS: usize = 4;
/// None until there is one to keep, or without the memory.
pub(crate) struct Store { all: *mut Prepared, keys: [Key; COUNT],
    /// When each was last asked for, counted in draws.
    used: [u32; COUNT], now: u32, pub tally: Tally,
    /// Whether the next one to be kept is there already, and to be compared.
    pub checking: bool }
/// The registers a draw may ask for: not where its vertices are, nor what a
/// matrix's or a palette's loading leaves behind, nor the viewport, the
/// material and the lights, which only its uniforms have: these are described
/// for each draw.
const ASKED: [core::ops::Range<usize>; 8] = [0x12..0x13, 0x15..0x2a, 0x2c..0x3a, 0x4e..0x54, 0x9b..0xb0, 0xb8..0xc4, 0xc5..0xcb, 0xcd..0xea];
/// They are looked at four at a time, in two runs with none of the lights
/// between them.
const RUNS: [core::ops::Range<usize>; 2] = [0x12..0x56, 0x9a..0xea];
const ASKED_BLOCKS: usize = (RUNS[0].end - RUNS[0].start)/4 + (RUNS[1].end - RUNS[1].start)/4;
static WHICH: [u32x4; ASKED_BLOCKS] = {
    let mut which = [[0; 4]; ASKED_BLOCKS];
    let mut i = 0;
    while i < ASKED.len() {
        let mut at = ASKED[i].start;
        while at < ASKED[i].end {
            let word = if at < RUNS[0].end { at - RUNS[0].start } else { at - RUNS[1].start + RUNS[0].end - RUNS[0].start };
            which[word/4][word%4] = !0;
            at += 1;
        }
        i += 1;
    }
    unsafe { core::mem::transmute(which) }
};
#[inline(always)]
fn asked(ge: &GeState) -> impl Iterator<Item = u32x4> + '_ {
    let [first, second] = RUNS.map(|run| ge.registers()[run].as_chunks::<4>().0);
    first.iter().chain(second).zip(&WHICH).map(|(&four, &which)| u32x4::from_array(four) & which)
}
impl Store {
    pub const fn new() -> Self { Self { all: core::ptr::null_mut(), keys: [Key::NONE; COUNT], used: [0; COUNT], now: 0, tally: Tally::NONE, checking: false } }
    /// Where one is of the same name and of the very same registers.
    pub fn find(&mut self, key: &Key, ge: &GeState) -> Option<usize> {
        self.now = self.now.wrapping_add(1);
        let first = key.places();
        let at = first + self.keys[first..first + WAYS].iter().position(|one| one == key)?;
        let kept = unsafe { &(*self.all.add(at)).registers };
        let other = kept.iter().zip(asked(ge)).fold(u32x4::splat(0), |other, (&kept, asked)| other | u32x4::from_array(kept) ^ asked);
        if other.reduce_or() != 0 { return None }
        self.used[at] = self.now;
        Some(at)
    }
    /// The one `find` found there.
    pub fn at(&mut self, at: usize) -> &mut Prepared {
        assert!(at < COUNT && self.keys[at] != Key::NONE);
        unsafe { &mut *self.all.add(at) }
    }
    pub fn keep(&mut self, one: Prepared) {
        if self.all.is_null() {
            self.all = unsafe { malloc(COUNT*core::mem::size_of::<Prepared>()) }.cast();
            if self.all.is_null() { return }
        }
        // In place of its like, or else of the one not asked for the longest.
        let first = one.key.places();
        let places = first..first + WAYS;
        let Some(at) = places.clone().find(|&at| self.keys[at] == one.key)
            .or_else(|| places.max_by_key(|&at| if self.keys[at] == Key::NONE { u32::MAX } else { self.now.wrapping_sub(self.used[at]) })) else { return };
        if core::mem::take(&mut self.checking) && self.keys[at] == one.key { self.tally.checked(unsafe { (*self.all.add(at)).agrees(&one) }); }
        (self.keys[at], self.used[at]) = (one.key, self.now);
        unsafe { self.all.add(at).write(one); }
    }
    pub fn clear(&mut self) { self.keys = [Key::NONE; COUNT]; }
}
impl Prepared {
    pub fn new(key: Key, ge: &GeState, want: Surface, deep: bool, fixed: Fixed, texture: Option<usize>, mixes: Option<(Mixes, bool, bool)>, raster: &Raster) -> Self {
        let mut registers = [[0; 4]; ASKED_BLOCKS];
        for (to, from) in registers.iter_mut().zip(asked(ge)) { *to = from.to_array(); }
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

#[cfg(test)]
mod tests {
    use super::*;
    use nativeres_core::command::Command;

    fn state(words: &[u32]) -> GeState {
        let mut ge = GeState::new();
        for &word in words { ge.set_register(Command(word)); }
        ge
    }
    fn keep(store: &mut Store, key: Key, ge: &GeState, cull: u32) {
        let fixed = Fixed { fog: None, lit: false, texgen: 0, source: 0, projective: false, which: [0; 2], cull };
        let want = Surface { stride: 512, height: 272, ..Surface::NONE };
        store.keep(Prepared::new(key, ge, want, false, fixed, None, None, &Raster::load(&want, core::ptr::null(), want.stride, 272)));
    }

    #[test]
    fn every_register_a_draw_asks_for_counts_and_no_other() {
        let ge = state(&[]);
        let key = Key::new(&ge, [1; 4], 0);
        let mut store = Store::new();
        keep(&mut store, key, &ge, 0);
        for register in 0..0xf0usize {
            let mut other = state(&[]);
            // (Setting one of these is all they do.)
            if register == 0x12 || ASKED[1..].iter().any(|range| range.contains(&register)) || [0x01..0x04, 0x42..0x4e, 0x54..0x59, 0x5b..0x9b].iter().any(|range| range.contains(&register)) {
                other.set_register(Command((register as u32) << 24 | (ge.registers()[register] ^ 0x10)));
            } else { continue }
            let counts = ASKED.iter().any(|range| range.contains(&register));
            assert_eq!(Key::new(&other, [1; 4], 0) == key, !counts, "{register:#x}");
            // Not even one of the same name is taken for it.
            assert_eq!(store.find(&key, &other).is_none(), counts, "{register:#x}");
        }
        assert!(store.find(&key, &ge).is_some());
        assert!(store.find(&Key::new(&ge, [2; 4], 0), &ge).is_none());
        assert!(store.find(&Key::new(&ge, [1; 4], 1), &ge).is_none());
    }

    #[test]
    fn the_one_not_asked_for_the_longest_makes_room() {
        let ge = state(&[]);
        let mut store = Store::new();
        // Names that all have the same places.
        let key = |n: u32| Key { palette: [n; 4], others: 0, sum: 1 };
        for n in 0..WAYS as u32 { keep(&mut store, key(n), &ge, n); }
        assert!(store.find(&key(0), &ge).is_some());
        keep(&mut store, key(99), &ge, 99);
        assert!(store.find(&key(1), &ge).is_none());
        for n in [0, 2, 3, 99] {
            let at = store.find(&key(n), &ge).unwrap();
            assert_eq!(store.at(at).fixed.cull, n);
        }
        store.clear();
        assert!((0..100).all(|n| store.find(&key(n), &ge).is_none()));
    }
}
