//! Meshes the backend keeps. Most of what a game draws are the same models in
//! every frame, and many several times in one. What is known of each here is
//! enough to say where it falls on the screen; its vertices and the names of
//! its triangles' corners are the backend's, under a serial number.
//!
//! A model is looked for by where its PRIMs say it is and what they make of
//! it. That says nothing of what is there now: it is only the same as long as
//! nothing has written to memory since, or if a digest of all it was read from
//! is the same.
// SPDX-License-Identifier: GPL-3.0-or-later
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
use crate::{kept::{self, Digest}, malloc, free, mesh::{Bounds, Piece}, tally::Tally};

/// Counted across every `Ge`, and never set back: a backend that outlives one
/// or forgets everything never takes another's model for its own. Four
/// billion are more than a console draws in years.
static SERIAL: AtomicU32 = AtomicU32::new(0);
fn serial() -> u32 { SERIAL.fetch_add(1, Relaxed).wrapping_add(1).max(1) }

/// Address and length of all that a model was read from.
#[derive(Clone, Copy)]
pub(crate) struct Sources { at: [(u32, u32); Self::MOST], count: usize }
impl Sources {
    const MOST: usize = 6;
    pub const NONE: Self = Self { at: [(0, 0); Self::MOST], count: 0 };
    /// For a model whose key says what the bytes are, wherever they lie.
    pub const NAMED: Self = Self { at: [(0, 0); Self::MOST], count: usize::MAX };
    /// The commands or the numbers of the next strip often lie between two:
    /// these few bytes are then taken for a part of it.
    const BETWEEN: u32 = 64;
    /// More than there is room for are none that can be asked for again.
    pub fn add(&mut self, address: u32, bytes: u32) {
        if self.count > Self::MOST { return }
        for (at, len) in &mut self.at[..self.count] {
            if address >= *at && address - *at <= *len + Self::BETWEEN { *len = (*len).max(address - *at + bytes); return }
        }
        if let Some(free) = self.at.get_mut(self.count) { *free = (address, bytes); }
        self.count += 1;
    }
    /// Those in the game's own memory: video memory is also written by what is
    /// drawn, and a curve's tiles all come from one place that is no memory.
    pub fn get(&self) -> Option<&[(u32, u32)]> {
        if self.count == usize::MAX { return Some(&[]) }
        self.at.get(..self.count).filter(|all| all.iter().all(|&(at, bytes)| at >= 0x0800_0000 && at.saturating_add(bytes) <= 0x0c00_0000))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Model {
    key: [u32; 5],
    /// `Models::now` when it was last known to be the same.
    seen: u32,
    /// `Models::tick` when it was last asked for.
    used: u32,
    sources: Sources,
    /// The digest of their bytes, once it has been asked for.
    bytes: Option<Digest>,
    /// In how many frames not to ask, and how many that will be after the next
    /// time it has changed.
    wait: u8, next: u8,
    /// Around all of its vertices, and what bones can make of it
    /// (`Bounds::weights`).
    pub bounds: Bounds, pub weights: Option<([f32; 8], [f32; 2])>,
    /// What the backend is to call it, 0 for nothing yet.
    pub serial: u32,
    /// The bytes of its vertices, and the corners of its triangles.
    pub size: u32, pub corners: u32,
    /// Whether every vertex has an opaque colour of its own.
    pub opaque: bool,
    /// What `made` says of the vertices and triangles, if they were kept.
    made: Option<u64>,
}
/// A sum of vertices and triangles as the backend gets them, to compare with.
/// It is not `kept::digest`, which has said that they are the same.
fn made(vertices: &[u8], triangles: &[u16]) -> u64 {
    let step = |sum: u64, word: u64| (sum.rotate_left(23) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let sum = vertices.chunks(8).fold(vertices.len() as u64, |sum, bytes| {
        let mut word = [0; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        step(sum, u64::from_le_bytes(word))
    });
    triangles.iter().fold(sum, |sum, &corner| step(sum, corner.into()))
}

/// Some of a model's triangles, in their order, and the box around them.
#[derive(Clone, Copy)]
pub(crate) struct Section {
    pub bounds: Bounds,
    /// The bones that move them, a bit each.
    pub bones: u8,
    /// Where the first is: in which PRIM, and which triangle of that.
    pub piece: u16, pub triangle: u16,
    /// Which corner of the model's is its first one, and how many there are.
    pub first: u16, pub corners: u16,
}
/// The sections of a model that was partly outside. Only those that are cut
/// have to be read then.
#[derive(Clone, Copy)]
pub(crate) struct Split { serial: u32, used: u32, count: usize, all: [Section; Self::MOST] }
impl Split {
    pub const MOST: usize = 16;
    pub fn new(serial: u32) -> Self {
        Self { serial, used: 0, count: 0, all: [Section { bounds: Bounds::EMPTY, bones: 0, piece: 0, triangle: 0, first: 0, corners: 0 }; Self::MOST] }
    }
    pub fn sections(&self) -> &[Section] { &self.all[..self.count] }
    /// Adds a part to the last section, or as a new one once that has `full`
    /// corners.
    pub fn add(&mut self, part: Section, full: u32) {
        if let Some(last) = self.count.checked_sub(1) {
            let last = &mut self.all[last];
            if u32::from(last.corners) < full || self.count == Self::MOST {
                last.corners += part.corners;
                last.bounds = last.bounds.join(&part.bounds);
                last.bones |= part.bones;
                return
            }
        }
        self.all[self.count] = part;
        self.count += 1;
    }
}
/// Few models are partly outside at a time.
const SPLITS: usize = 96;
/// A frame of a large scene has several hundred, each with one of four places.
const COUNT: usize = 1024;
const WAYS: usize = 4;
/// Why models were not found, or not kept (`ge_store_misses`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Misses {
    /// None of this name; one whose bytes have not been looked at yet; bytes
    /// that can't be read; other bytes than before.
    pub new: u32, pub waiting: u32, pub unreadable: u32, pub changed: u32,
    /// Not kept: from more places than there is room for, or from none that
    /// can be looked at again.
    pub nowhere: u32,
    /// Found, but the backend had it no longer or not yet.
    pub gone: u32,
}
/// None until there is one to keep, or without the memory.
pub(crate) struct Models { all: *mut Model, splits: *mut Split,
    /// A part of each one's name, 0 for none.
    short: [u16; COUNT], tick: u32, pub now: u32, pub tally: Tally, pub misses: Misses }
impl Models {
    pub const fn new() -> Self { Self { all: core::ptr::null_mut(), splits: core::ptr::null_mut(), short: [0; COUNT], tick: 0, now: 1, tally: Tally::NONE, misses: Misses { new: 0, waiting: 0, unreadable: 0, changed: 0, nowhere: 0, gone: 0 } } }
    /// Memory may hold something else from here on.
    pub fn changed(&mut self) { self.now = self.now.wrapping_add(1); }
    pub fn clear(&mut self) { self.short = [0; COUNT]; }
    /// Names a model by the PRIMs that draw it, in this vertex format.
    pub fn key(pieces: &[Piece], format: u32) -> [u32; 5] {
        let words = unsafe { core::slice::from_raw_parts(pieces.as_ptr().cast::<u32>(), 4*pieces.len()) };
        let [a, b, c, d] = kept::digest_words(kept::EMPTY, words);
        [a, b, c, d, format & 0xff_ffff | (pieces.len() as u32) << 24]
    }
    /// Names one that lies where other models take turns by what is there:
    /// `contents` is a digest of its bytes and of how its PRIMs share them.
    pub fn name(contents: Digest, pieces: usize, format: u32) -> [u32; 5] {
        let [a, b, c, d] = contents;
        [a, b, c, d, format & 0xff_ffff | (pieces as u32) << 24]
    }
    /// The first of its places, and what `short` says there.
    fn places(key: &[u32; 5]) -> (usize, u16) {
        let all = (key[0].rotate_left(5) ^ key[1].rotate_left(11) ^ key[2].rotate_left(17) ^ key[3] ^ key[4]).wrapping_mul(0x9e37_79b1);
        ((all >> 16) as usize % (COUNT/WAYS)*WAYS, all as u16 | 1)
    }
    fn place(&self, key: &[u32; 5]) -> Option<usize> {
        let (first, short) = Self::places(key);
        (first..first + WAYS).find(|&at| self.short[at] == short && unsafe { (*self.all.add(at)).key == *key })
    }
    /// The model, if what it was read from is still the same. `digest` is of
    /// all of these bytes now, `None` if they can't be read.
    pub fn find(&mut self, key: &[u32; 5], digest: impl FnOnce(&[(u32, u32)]) -> Option<Digest>) -> Option<Model> {
        self.tally.asked = self.tally.asked.wrapping_add(1);
        let Some(at) = self.place(key) else { self.misses.new = self.misses.new.wrapping_add(1); return None };
        self.tick = self.tick.wrapping_add(1);
        let model = unsafe { &mut *self.all.add(at) };
        model.used = self.tick;
        if model.seen != self.now {
            let misses = &mut self.misses;
            let why = match (model.bytes, model.sources.get()) {
                (None, _) => Some(&mut misses.waiting),
                (_, None) => Some(&mut misses.nowhere),
                (Some(was), Some(sources)) => match digest(sources) {
                    None => Some(&mut misses.unreadable),
                    Some(now) if now != was => Some(&mut misses.changed),
                    Some(_) => None,
                },
            };
            if let Some(count) = why { *count = count.wrapping_add(1); return None }
            model.seen = self.now;
            model.next = 0;
        }
        // Not before it has come a second time: the backend would only lose
        // others to one that never does.
        if model.serial == 0 { model.serial = serial(); }
        Some(*model)
    }
    /// Whether the next `keep` of this one is for good, and wants to know its
    /// triangles as well.
    pub fn stays(&self, key: &[u32; 5]) -> bool {
        self.place(key).is_some_and(|at| { let was = unsafe { &*self.all.add(at) }; was.bytes.is_none() && was.wait <= 1 })
    }
    /// Keeps what is known of one just read. One that changes all the time is not worth the look at its
    /// bytes, but may still be drawn several times until it does.
    pub fn keep(&mut self, key: [u32; 5], sources: Sources, digest: impl FnOnce(&[(u32, u32)]) -> Option<Digest>,
        bounds: Bounds, weights: Option<([f32; 8], [f32; 2])>, vertices: &[u8], triangles: &[u16], corners: u32, opaque: bool) {
        let Some(from) = sources.get() else { self.misses.nowhere = self.misses.nowhere.wrapping_add(1); return };
        if self.all.is_null() {
            self.all = unsafe { malloc(COUNT*core::mem::size_of::<Model>()) }.cast();
            if self.all.is_null() { return }
        }
        let was = self.place(&key);
        let (first, short) = Self::places(&key);
        // Else in place of the one unused for longest.
        let at = was.unwrap_or_else(|| (first..first + WAYS)
            .max_by_key(|&at| if self.short[at] == 0 { u32::MAX } else { self.tick.wrapping_sub(unsafe { (*self.all.add(at)).used }) }).unwrap_or(first));
        let was = was.map(|at| unsafe { *self.all.add(at) });
        self.tick = self.tick.wrapping_add(1);
        let (mut wait, mut next) = (1, 0);
        if let Some(was) = &was {
            // Its bytes were looked at and others, or not yet.
            // (As `stays` has it.)
            (wait, next) = if was.bytes.is_some() { let n = (2*was.next + 1).min(63); (n, n) } else { (was.wait.saturating_sub(1), was.next) };
        }
        let bytes = if wait == 0 { digest(from) } else { None };
        let made = bytes.map(|_| made(vertices, triangles));
        let size = vertices.len() as u32;
        let model = Model { made, key, seen: self.now, used: self.tick, sources, bytes, wait, next, bounds, weights, serial: 0, size, corners, opaque };
        unsafe { self.all.add(at).write(model); }
        self.short[at] = short;
    }
    /// The sections of the model with this serial number.
    pub fn split(&mut self, serial: u32) -> Option<Split> {
        if self.splits.is_null() { return None }
        let split = unsafe { core::slice::from_raw_parts_mut(self.splits, SPLITS) }.iter_mut().find(|split| split.serial == serial)?;
        split.used = self.tick;
        Some(*split)
    }
    /// Keeps one, in place of the one unused for longest.
    pub fn keep_split(&mut self, split: Split) {
        if self.splits.is_null() {
            self.splits = unsafe { malloc(SPLITS*core::mem::size_of::<Split>()) }.cast();
            if self.splits.is_null() { return }
            for at in 0..SPLITS { unsafe { self.splits.add(at).write(Split::new(0)); } }
        }
        let splits = unsafe { core::slice::from_raw_parts_mut(self.splits, SPLITS) };
        let tick = self.tick;
        if let Some(at) = splits.iter_mut().max_by_key(|split| if split.serial == 0 { u32::MAX } else { tick.wrapping_sub(split.used) }) { *at = Split { used: tick, ..split }; }
    }
    /// Compares a model that was found with what its PRIMs come to now. False
    /// if it was another.
    pub fn check(&mut self, model: &Model, bounds: Bounds, weights: Option<([f32; 8], [f32; 2])>, vertices: &[u8], triangles: &[u16], opaque: bool) -> bool {
        self.tally.checked((model.bounds, model.weights, model.size as usize, model.corners as usize, model.opaque) == (bounds, weights, vertices.len(), triangles.len(), opaque)
            && model.made.is_none_or(|was| was == made(vertices, triangles)))
    }
}
impl Drop for Models { fn drop(&mut self) { unsafe { free(self.all.cast()); free(self.splits.cast()); } } }
