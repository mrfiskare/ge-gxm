//! Textures the backend keeps from one draw, and one frame, to the next. A game
//! goes through its textures again in every frame, and decoding one takes far
//! longer than telling that its bytes are still the same.
//!
//! What is kept here is what a texture was decoded from: the registers, the
//! part of the palette it can reach and a digest of its bytes. The texels are
//! with the backend, under the decode's serial number.
// SPDX-License-Identifier: GPL-3.0-or-later
use core::simd::{cmp::{SimdPartialEq, SimdPartialOrd}, simd_swizzle, u16x8, u32x4, u64x2, Select};
use super::{free, malloc};
use crate::{ahead::Ahead, vram::Vram};

/// Four sums, each of which soon depends on every word before. No step loses
/// anything, so bytes that differ in one word never have the same digest.
pub(crate) type Digest = [u32;4];
pub(crate) const EMPTY: Digest = [0x9e37_79b1,0x85eb_ca77,0xc2b2_ae3d,0x27d4_eb2f];
#[inline(always)]
fn mix(sums: u32x4, words: u32x4) -> u32x4 {
    let product = (sums ^ words)*u32x4::splat(0x9e37_79b1);
    // Half a word around is one instruction, and one that the compiler cannot
    // turn into a second multiplication, which is the slowest of all here.
    let halves: u16x8 = unsafe { core::mem::transmute(product) };
    unsafe { core::mem::transmute::<u16x8, u32x4>(simd_swizzle!(halves, [1, 0, 3, 2, 5, 4, 7, 6])) }
}
/// Has the sums depend on each other between two blocks. In a list of vertices
/// that all move up a little, it is always the same word of a block that
/// changes: by itself, its sum would have only 32 bits to tell them apart.
#[inline(always)]
fn spread(sums: u32x4) -> u32x4 {
    let sums = sums.rotate_elements_left::<1>();
    // Each first one of two is added to the second.
    let pairs: u64x2 = unsafe { core::mem::transmute(sums) };
    sums + unsafe { core::mem::transmute::<u64x2, u32x4>(pairs << 32) }
}
/// 64 bytes at a time in four digests side by side. The console's cores wait
/// for each step's result before the next one of the same digest, and four fill
/// that time. It also reads ahead: most of this is not in the caches.
#[inline(always)]
fn side_by_side(sums: u32x4, stripes: &[[u8; 64]]) -> u32x4 {
    if stripes.is_empty() { return sums }
    let (mut a, mut b, mut c, mut d) = (sums, sums ^ u32x4::splat(EMPTY[1]), sums ^ u32x4::splat(EMPTY[2]), sums ^ u32x4::splat(EMPTY[3]));
    for stripe in stripes {
        ahead(stripe);
        let at = |k: usize| words(&stripe.as_chunks::<16>().0[k]);
        (a, b, c, d) = (mix(spread(a), at(0)), mix(spread(b), at(1)), mix(spread(c), at(2)), mix(spread(d), at(3)));
    }
    // Each of them can be told from the result, if the other three are known.
    [b, c, d].into_iter().fold(a, |sums, other| mix(spread(sums), other))
}
#[inline(always)]
fn ahead(stripe: &[u8; 64]) {
    #[cfg(target_arch = "arm")]
    unsafe {
        let at = stripe.as_ptr();
        core::arch::asm!("pld [{0}, #256]", "pld [{0}, #288]", in(reg) at, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(target_arch = "arm"))]
    let _ = stripe;
}
pub(crate) fn digest(sums: Digest, bytes: &[u8]) -> Digest {
    let (stripes, rest) = bytes.as_chunks::<64>();
    let (blocks, rest) = rest.as_chunks::<16>();
    let mut sums = side_by_side(u32x4::from_array(sums), stripes);
    for block in blocks { sums = mix(spread(sums), words(block)); }
    // Of the last block, byte by byte into the four sums by turns.
    let mut left = rest;
    while !left.is_empty() {
        let n = left.len().min(4);
        let mut words = [0; 4];
        for (word, &byte) in words.iter_mut().zip(&left[..n]) { *word = byte as u32; }
        sums = some(n, mix(sums, u32x4::from_array(words)), sums);
        left = &left[n..];
    }
    sums.to_array()
}
pub(crate) fn digest_words(sums: Digest, words: &[u32]) -> Digest {
    let (blocks, rest) = words.as_chunks::<4>();
    let bytes = unsafe { core::slice::from_raw_parts(blocks.as_ptr().cast::<u8>(), 16*blocks.len()) };
    let mut sums = u32x4::from_array(digest(sums, bytes));
    if !rest.is_empty() {
        let mut words = [0; 4];
        words[..rest.len()].copy_from_slice(rest);
        sums = some(rest.len(), mix(sums, u32x4::from_array(words)), sums);
    }
    sums.to_array()
}
/// A digest of several others.
pub(crate) fn joined(sums: Digest, one: Digest) -> Digest { digest_words(sums, &one) }
/// The digests of ranges of memory, for as long as it can't have changed:
/// what several textures or models are read from is looked at once.
pub(crate) struct Ranges {
    /// Address, length, `now`, `Vram::written` and the digest, two for each
    /// hash with the one used last in front: the levels of a texture are asked
    /// for in turns.
    known: [[(u32, u32, u32, u32, Digest); 2]; Self::COUNT],
    /// Counts the times memory may have changed.
    now: u32,
    /// What another thread makes in advance, or null.
    pub ahead: *mut Ahead,
}
impl Ranges {
    const COUNT: usize = 128;
    pub const NONE: Self = Self { known: [[(0, 0, 0, 0, EMPTY); 2]; Self::COUNT], now: 1, ahead: core::ptr::null_mut() };
    pub fn changed(&mut self) {
        if let Some(ahead) = unsafe { self.ahead.as_mut() } { ahead.changed(); }
        self.now = self.now.wrapping_add(1);
        // Once around, what is old would seem new.
        if self.now == 0 { *self = Self { ahead: self.ahead, ..Self::NONE }; }
    }
    /// Of `len` bytes at `address`, which `read` finds. Those in video memory
    /// are only remembered with `vram`, where guest memory has them.
    pub fn digest(&mut self, address: u32, len: u32, vram: Option<&Vram>, read: impl FnOnce() -> *const u8) -> Option<Digest> {
        let hash = (address.rotate_left(16) ^ address ^ len.rotate_left(9)).wrapping_mul(0x9e37_79b1);
        let known = &mut self.known[(hash >> 25) as usize % Self::COUNT];
        let plain = address & 0x3fff_ffff >= 0x0800_0000;
        let now = self.now;
        let holds = |known: &(u32, u32, u32, u32, Digest)| (known.0, known.1, known.2) == (address, len, now)
            && (plain || vram.is_some_and(|vram| !vram.written_since(address, len, known.3)));
        if holds(&known[0]) { return Some(known[0].4) }
        known.swap(0, 1);
        if holds(&known[0]) { return Some(known[0].4) }
        let ahead = unsafe { self.ahead.as_mut() }.filter(|_| plain).and_then(|ahead| ahead.take(address, len));
        let sums = if let Some(sums) = ahead { sums } else {
            let bytes = read();
            if bytes.is_null() { return None }
            digest(EMPTY, unsafe { core::slice::from_raw_parts(bytes, len as usize) })
        };
        if plain || vram.is_some() { known[0] = (address, len, now, vram.map_or(0, Vram::written), sums); }
        Some(sums)
    }
}
/// For the backend (room.h), which compares textures that nobody keeps.
#[no_mangle]
pub unsafe extern "C" fn ge_digest(words: *const u32, count: u32, sums: *mut Digest) {
    *sums = digest_words(EMPTY, core::slice::from_raw_parts(words, count as usize));
}
#[inline(always)]
fn words(block: &[u8; 16]) -> u32x4 { u32x4::from_array(unsafe { block.as_ptr().cast::<[u32; 4]>().read_unaligned() }) }
/// The first `n` of the new sums, and the others as they were.
#[inline(always)]
fn some(n: usize, new: u32x4, old: u32x4) -> u32x4 {
    u32x4::from_array([0, 1, 2, 3]).simd_lt(u32x4::splat(n as u32)).select(new, old)
}

/// Address and length of what each level was read from, and how many.
pub(crate) type Sources = ([(u32,u32);8],usize);

/// What a texture is asked for by.
#[derive(Clone,Copy,PartialEq)]
pub(crate) struct Key { pub registers: [u32;30], pub palette: Digest }
impl Key {
    fn short(&self) -> u32 { let d = digest_words(self.palette, &self.registers); (d[0]^d[1].rotate_left(8)^d[2].rotate_left(16)^d[3].rotate_left(24)) | 1 }
}
#[derive(Clone,Copy)]
pub(crate) struct Entry {
    pub key: Key, pub bytes: Digest, pub sources: Sources,
    pub declared: (u32,u32), pub sizes: [f32;4], pub size: (u32,u32,u32), pub indexed: bool, pub opaque: bool, pub serial: u32,
    /// When its bytes were last known to be the same: `Kept::now`, and
    /// `Vram::written` where they are in video memory.
    pub seen: (u32,u32),
}

/// How many textures are known: a frame of a large scene has a few hundred.
pub(crate) const COUNT: usize = 512;
pub(crate) struct Kept {
    entries: *mut Entry,
    /// `Key::short` of each entry, 0 for none, and when it was last used.
    short: [u32;COUNT],
    used: [u32;COUNT],
    /// Where the last one of each of 256 kinds of key was.
    near: [u16;256],
    tick: u32,
    /// The tick when guest memory last may have changed and the time before.
    frames: [u32;2],
    /// Which entry goes next where all are in use.
    turn: usize,
    /// Counts the times guest memory may have changed.
    pub now: u32,
    /// What the caller last named its memory (`ge_memory`), 0 for nothing.
    pub memory: u32,
}
impl Kept {
    pub(crate) const fn new() -> Self { Self { entries: core::ptr::null_mut(), short: [0;COUNT], used: [0;COUNT], near: [0;256], tick: 0, frames: [0;2], turn: 0, now: 1, memory: 0 } }
    pub(crate) fn changed(&mut self) {
        self.now = self.now.wrapping_add(1);
        self.frames = [self.frames[1], self.tick];
    }
    /// The entry last used for this key, if it is still there and no other has
    /// been in its place since.
    pub(crate) fn last(&self, key: &Key) -> Option<usize> {
        let short = key.short();
        let i = self.near[(short >> 8 & 255) as usize] as usize;
        (self.short[i] == short && unsafe { (*self.entries.add(i)).key == *key }).then_some(i)
    }
    /// The first entry from `from` on for this key: where it is.
    pub(crate) fn next(&self, key: &Key, from: usize) -> Option<usize> {
        let short = key.short();
        let mut at = from;
        while at < COUNT {
            // Sixteen in one look, once at a multiple of it.
            if at%16 == 0 {
                let some = |k: usize| u32x4::from_slice(&self.short[at+k..at+k+4]).simd_eq(u32x4::splat(short));
                if !(some(0) | some(4) | some(8) | some(12)).any() { at += 16; continue }
            }
            if self.short[at] == short && unsafe { (*self.entries.add(at)).key == *key } { return Some(at) }
            at += 1;
        }
        None
    }
    pub(crate) fn entry(&mut self, at: usize) -> &mut Entry {
        assert!(self.short[at] != 0);
        self.tick = self.tick.wrapping_add(1);
        self.used[at] = self.tick;
        self.near[(self.short[at] >> 8 & 255) as usize] = at as u16;
        unsafe { &mut *self.entries.add(at) }
    }
    /// In place of the one for the same bytes, or the one unused for longest.
    /// Where that one was used only a frame ago, there are more than can be
    /// kept, and all taking turns would keep none: then only a quarter do.
    pub(crate) fn insert(&mut self, entry: Entry) -> Option<usize> {
        if self.entries.is_null() {
            self.entries = unsafe { malloc(COUNT*core::mem::size_of::<Entry>()) }.cast();
            if self.entries.is_null() { return None }
        }
        let mut same = self.next(&entry.key, 0);
        while let Some(i) = same {
            if unsafe { (*self.entries.add(i)).bytes == entry.bytes } { break }
            same = self.next(&entry.key, i+1);
        }
        let at = same.unwrap_or_else(|| {
            let age = |i: usize| if self.short[i] == 0 { u32::MAX } else { self.tick.wrapping_sub(self.used[i]) };
            let oldest = (0..COUNT).max_by_key(|&i| age(i)).unwrap_or(0);
            if age(oldest) >= self.tick.wrapping_sub(self.frames[0]) { return oldest }
            self.turn = (self.turn+1)%(COUNT/4);
            self.turn
        });
        self.short[at] = entry.key.short();
        self.tick = self.tick.wrapping_add(1);
        self.used[at] = self.tick;
        unsafe { self.entries.add(at).write(entry); }
        Some(at)
    }
    /// Whether entry `at` is still the one with this serial number.
    pub(crate) fn is(&self, at: usize, serial: u32) -> bool {
        self.short[at] != 0 && unsafe { (*self.entries.add(at)).serial == serial }
    }
}
impl Drop for Kept { fn drop(&mut self) { unsafe { free(self.entries.cast()); } } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_sums_are_what_they_were() {
        let mix = |sum: u32, word: u32| (sum ^ word).wrapping_mul(0x9e37_79b1).rotate_left(16);
        let spread = |s: Digest| [s[1], s[2].wrapping_add(s[1]), s[3], s[0].wrapping_add(s[3])];
        let words: [u32; 55] = core::array::from_fn(|i| (i as u32 + 1).wrapping_mul(0x1234_5677));
        let bytes: [u8; 220] = core::array::from_fn(|i| words[i/4].to_le_bytes()[i%4]);
        let next = |sums: Digest, block: &Digest| {
            let sums = spread(sums);
            core::array::from_fn(|i| mix(sums[i], block[i]))
        };
        let whole = |n: usize| {
            let (stripes, rest) = words[..n].as_chunks::<4>().0.as_chunks::<4>();
            let mut four: [Digest; 4] = core::array::from_fn(|k| EMPTY.map(|sum| if k == 0 { sum } else { sum ^ EMPTY[k] }));
            for stripe in stripes { for (sums, block) in four.iter_mut().zip(stripe) { *sums = next(*sums, block); } }
            let sums = if stripes.is_empty() { EMPTY } else { four[1..].iter().fold(four[0], next) };
            rest.iter().fold(sums, next)
        };
        for n in 0..=55 {
            let mut want = whole(n);
            for (i, &word) in words[n/4*4..n].iter().enumerate() { want[i] = mix(want[i], word); }
            assert_eq!(digest_words(EMPTY, &words[..n]), want);
        }
        for n in 0..=220 {
            let mut want = whole(n/16*4);
            for (i, &byte) in bytes[n/16*16..n].iter().enumerate() { want[i&3] = mix(want[i&3], byte as u32); }
            assert_eq!(digest(EMPTY, &bytes[..n]), want);
        }
    }
    /// Meshes of eight vertices that differ only in their heights: among so
    /// many, no 32 bits of their digests are enough, but 64 are.
    #[test]
    fn what_differs_in_one_part_of_its_vertices_has_other_sums() {
        let mut state = 1u32;
        let mut next = || { state ^= state << 13; state ^= state >> 17; state ^= state << 5; state };
        let mut words: [u32; 32] = core::array::from_fn(|_| next());
        for (of, pair) in [(0, [0, 1]), (1, [2, 3]), (2, [0, 3]), (3, [1, 2])] {
            let mut all: Vec<Digest> = (0..300_000).map(|_| {
                for vertex in 0..8 { words[4*vertex + of] = (next() as f32).to_bits(); }
                digest_words(EMPTY, &words)
            }).collect();
            all.sort();
            assert!(all.windows(2).all(|two| two[0] != two[1]));
            let mut halves: Vec<[u32; 2]> = all.iter().map(|d| pair.map(|i| d[i])).collect();
            halves.sort();
            assert!(halves.windows(2).all(|two| two[0] != two[1]), "word {of}, sums {pair:?}");
        }
    }
}
