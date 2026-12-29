//! Digests a second thread makes in advance. Most of what a frame draws is
//! what the last one drew, and telling that by the bytes takes reading all of
//! them. The ranges a frame asks for are noted here, and in the next frame a
//! thread that has nothing else to do goes through them ahead of the lists'
//! walk. The walk takes a digest that is there, and makes any other itself: who
//! made it is all that differs.
//!
//! One thread walks, and one at most works beside it.
// SPDX-License-Identifier: GPL-3.0-or-later
use core::{cell::UnsafeCell, ffi::c_void, sync::atomic::{AtomicU32, Ordering::{Acquire, Relaxed, Release, SeqCst}}};
use crate::{Read, kept::{digest, Digest, EMPTY}, malloc};

struct Range { address: u32, bytes: u32,
    /// `FREE`, or who has it.
    state: AtomicU32,
    /// Written by the one who took it, before `MADE`.
    digest: UnsafeCell<Digest> }
const FREE: u32 = 0;
const TAKEN: u32 = 1;
const MADE: u32 = 2;

/// The ranges of a frame, in the order they were asked for.
struct Asked { all: [Range; Self::MOST], count: u32,
    /// Where one is in `all`, one more than that: 0 is none.
    places: [u16; Self::PLACES] }
impl Asked {
    const MOST: usize = 640;
    const PLACES: usize = 2048;
    /// The place of a range, or the free one where it would go.
    fn place(&self, address: u32, bytes: u32) -> usize {
        let hash = (address.rotate_left(16) ^ address ^ bytes.rotate_left(9)).wrapping_mul(0x9e37_79b1);
        let mut at = (hash >> 21) as usize;
        loop {
            let one = self.places[at % Self::PLACES] as usize;
            if one == 0 || (self.all[one - 1].address, self.all[one - 1].bytes) == (address, bytes) { return at % Self::PLACES }
            at += 1;
        }
    }
    fn find(&self, address: u32, bytes: u32) -> Option<&Range> {
        (self.places[self.place(address, bytes)] as usize).checked_sub(1).map(|one| &self.all[one])
    }
    fn add(&mut self, address: u32, bytes: u32) {
        let at = self.place(address, bytes);
        if self.places[at] != 0 || self.count as usize == Self::MOST { return }
        let one = &mut self.all[self.count as usize];
        (one.address, one.bytes, one.state) = (address, bytes, AtomicU32::new(FREE));
        self.count += 1;
        self.places[at] = self.count as u16;
    }
}

pub struct Ahead {
    /// The last frame's ranges, which are gone through, and this one's.
    frames: [UnsafeCell<Asked>; 2],
    /// Which of the two is this one's.
    now: usize,
    /// Of the last one's, the next to look at.
    next: AtomicU32,
    /// Whether there may be more to do, and whether a thread is at it.
    open: AtomicU32, busy: AtomicU32,
    read: Option<Read>, user: *mut c_void,
    /// Memory may have changed since the frame started.
    changed: bool,
    /// Digests taken, and those the walk had to make.
    pub taken: u32, pub missed: u32,
}
impl Ahead {
    /// More than this at once would keep the thread from what it is for.
    const LONGEST: u32 = 256 << 10;
    /// # Safety
    /// The pointer is one from here or null. It is never freed while a thread
    /// may work.
    pub unsafe fn new() -> *mut Self {
        let new = malloc(size_of::<Self>()).cast::<Self>();
        if new.is_null() { return new }
        // (All of it is numbers, and no callback is zero.)
        new.write_bytes(0, 1);
        new
    }
    /// Starts a frame. `read` is called by the other thread, and what it gives
    /// has to stay as it is until `end`.
    /// # Safety
    /// No thread is at work (`end`).
    pub unsafe fn begin(this: *mut Self, read: Read, user: *mut c_void) {
        let ahead = &mut *this;
        ahead.now ^= 1;
        let asked = ahead.frames[ahead.now].get_mut();
        asked.count = 0;
        asked.places.fill(0);
        (ahead.read, ahead.user, ahead.changed) = (Some(read), user, false);
        (ahead.taken, ahead.missed) = (0, 0);
        ahead.next.store(0, Relaxed);
        ahead.open.store(1, SeqCst);
    }
    /// Whether nobody works here any more, and will not until the next frame.
    /// # Safety
    /// `this` is one from `new`.
    pub unsafe fn end(this: *mut Self) -> bool {
        (*this).open.store(0, SeqCst);
        (*this).busy.load(SeqCst) == 0
    }
    /// Does a little of what there is, and says whether there may be more.
    /// # Safety
    /// `this` is one from `new`; one thread at a time.
    pub unsafe fn work(this: *const Self) -> bool {
        (*this).busy.store(1, SeqCst);
        let more = (*this).open.load(SeqCst) != 0 && Self::make(this);
        (*this).busy.store(0, SeqCst);
        more
    }
    unsafe fn make(this: *const Self) -> bool {
        // (`begin` alone changes these, and never while this runs.)
        let (read, user, asked) = ((*this).read, (*this).user, &*(*this).frames[(*this).now ^ 1].get());
        let Some(read) = read else { return false };
        loop {
            let at = (*this).next.fetch_add(1, Relaxed);
            if at >= asked.count { (*this).next.store(asked.count, Relaxed); return false }
            let one = &asked.all[at as usize];
            if one.bytes > Self::LONGEST || one.state.compare_exchange(FREE, TAKEN, Acquire, Relaxed).is_err() { continue }
            let bytes = read(user, one.address, one.bytes);
            if !bytes.is_null() {
                *one.digest.get() = digest(EMPTY, core::slice::from_raw_parts(bytes, one.bytes as usize));
                one.state.store(MADE, Release);
            }
            return true
        }
    }
    /// Memory may be another from here on. Games seldom do that within a frame:
    /// the walk then makes the rest of them itself.
    pub fn changed(&mut self) { self.changed = true; }
    /// The digest of a range, if it is there. The walk asks once for each.
    pub fn take(&mut self, address: u32, bytes: u32) -> Option<Digest> {
        if self.open.load(Relaxed) == 0 { return None }
        self.frames[self.now].get_mut().add(address, bytes);
        // (Shared with the other thread, which writes only what it took.)
        let last = unsafe { &*self.frames[self.now ^ 1].get() };
        let found = last.find(address, bytes).filter(|one| one.state.compare_exchange(FREE, TAKEN, Relaxed, Acquire) == Err(MADE))
            .filter(|_| !self.changed)
            .map(|one| unsafe { *one.digest.get() });
        if found.is_some() { self.taken += 1; } else { self.missed += 1; }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    struct Memory { now: Vec<u8>, reads: AtomicU32 }
    extern "C" fn read(user: *mut c_void, address: u32, bytes: u32) -> *const u8 {
        let memory = unsafe { &*user.cast::<Memory>() };
        memory.reads.fetch_add(1, Relaxed);
        memory.now.get(address as usize..(address + bytes) as usize).map_or(core::ptr::null(), <[u8]>::as_ptr)
    }
    fn memory(fill: u32) -> Memory {
        Memory { now: (0..65536u32).map(|i| (i.wrapping_mul(fill) >> 7) as u8).collect(), reads: AtomicU32::new(0) }
    }
    fn right(memory: &Memory, address: u32, bytes: u32) -> Digest { digest(EMPTY, &memory.now[address as usize..(address + bytes) as usize]) }

    #[test]
    fn a_digest_made_ahead_is_of_the_new_frames_bytes() {
        unsafe {
            let ahead = Ahead::new();
            let (first, second) = (memory(77), memory(12345));
            let user = |m: &Memory| (&raw const *m).cast_mut().cast();
            let ranges = [(0, 100), (100, 4000), (40000, 64), (65000, 2000)];
            Ahead::begin(ahead, read, user(&first));
            assert!(!Ahead::work(ahead));
            for (at, n) in ranges { assert_eq!((*ahead).take(at, n), None); }
            assert!(Ahead::end(ahead));
            Ahead::begin(ahead, read, user(&second));
            // The walk is first with one, and one can't be read.
            assert_eq!((*ahead).take(0, 100), None);
            while Ahead::work(ahead) {}
            assert_eq!(second.reads.load(Relaxed), 3);
            assert_eq!((*ahead).take(100, 4000), Some(right(&second, 100, 4000)));
            assert_eq!((*ahead).take(40000, 64), Some(right(&second, 40000, 64)));
            assert_eq!((*ahead).take(65000, 2000), None);
            assert_eq!((*ahead).take(100, 3999), None);
            (*ahead).changed();
            assert_eq!((*ahead).take(100, 4000), None);
            // Nothing once the frame has ended.
            assert!(Ahead::end(ahead) && !Ahead::work(ahead));
            assert_eq!((*ahead).take(100, 4000), None);
            crate::free(ahead.cast());
        }
    }

    /// Two threads at once, more ranges than there is room for, and a frame
    /// that may end at any time.
    #[test]
    fn a_thread_beside_the_walk_never_gives_a_wrong_one() {
        struct Shared(*mut Ahead);
        unsafe impl Send for Shared {}
        let ahead = unsafe { Ahead::new() };
        let quit = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (shared, stop) = (Shared(ahead), &quit);
            scope.spawn(move || { let shared = shared; while !stop.load(Relaxed) { if !unsafe { Ahead::work(shared.0) } { std::thread::yield_now(); } } });
            // (Also if this one fails.)
            struct Quits<'a>(&'a AtomicBool);
            impl Drop for Quits<'_> { fn drop(&mut self) { self.0.store(true, Relaxed); } }
            let _quits = Quits(&quit);
            let (mut taken, mut seed) = (0, 1u32);
            let mut frame = 0u32;
            // (On a busy machine the other thread gets few turns.)
            while frame < 60 || taken <= 500 {
                frame += 1;
                assert!(frame < 1 << 20, "{taken}");
                let memory = memory(frame.wrapping_mul(2654435761));
                unsafe { Ahead::begin(ahead, read, (&raw const memory).cast_mut().cast()); }
                let ranges = if frame % 5 == 0 { 100 } else { 800 };
                for i in 0..ranges {
                    seed = seed.wrapping_mul(0x9e37_79b1).wrapping_add(7);
                    let (at, n) = (i*67, 16 + i % 90);
                    if let Some(found) = unsafe { (*ahead).take(at, n) } { taken += 1; assert_eq!(found, right(&memory, at, n)); }
                    else if seed & 7 == 0 { core::hint::black_box(right(&memory, 0, 1000)); }
                }
                while !unsafe { Ahead::end(ahead) } { std::hint::spin_loop(); }
            }
        });
        unsafe { crate::free(ahead.cast()); }
    }
}
