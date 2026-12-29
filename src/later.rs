// SPDX-License-Identifier: GPL-3.0-or-later
//! Block transfers from main memory into video memory, made once something
//! needs them. A game may bring each of its models to the same place in video
//! memory, lists, vertices and textures, and draw it from there: what reads
//! them is handed the bytes where they came from, and what the next model
//! takes the place of is never copied.
//!
//! This stands between the front end and the caller's memory while a list
//! runs. No two copies that wait have a byte of video memory in common, so
//! their order says nothing.

use crate::{vram::VRAM, Read, Write};
use core::ffi::c_void;

#[derive(Clone, Copy)]
struct Copy { from: u32, to: u32, bytes: u32 }
impl Copy {
    const NONE: Self = Self { from: 0, to: 0, bytes: 0 };
    fn meets(&self, to: u32, bytes: u32) -> bool { self.to < to + bytes && to < self.to + self.bytes }
}
const COUNT: usize = 16;
/// `to` is an offset into video memory.
pub(crate) struct Later { read: Read, write: Option<Write>, user: *mut c_void, copies: [Copy; COUNT], count: usize, failed: bool }

/// Where an address in video memory is, unless it is in a mirror that shuffles
/// what it shows.
fn offset(address: u32, bytes: u32) -> Option<u32> {
    let at = address.wrapping_sub(0x0400_0000);
    (at < VRAM && bytes <= VRAM - at).then_some(at)
}
impl Later {
    pub(crate) fn new(read: Read, write: Option<Write>, user: *mut c_void) -> Self {
        Self { read, write, user, copies: [Copy::NONE; COUNT], count: 0, failed: false }
    }
    /// What takes the caller's place: `read` and `write` below, with this.
    pub(crate) fn user(&mut self) -> *mut c_void { (self as *mut Self).cast() }
    /// Whether these bytes will be copied when they are needed.
    pub(crate) fn copy(&mut self, from: u32, to: u32, bytes: u32) -> bool {
        // (What reads them may count on how they are aligned.)
        let Some(to) = offset(to, bytes).filter(|to| (to ^ from) & 15 == 0 && from >= 0x0800_0000 && bytes != 0) else { return false };
        // There may be two more afterwards: one that waits comes apart if these
        // bytes are in its middle.
        while self.count > COUNT - 2 {
            let least = (0..self.count).min_by_key(|&i| self.copies[i].bytes).unwrap_or(0);
            self.make(least);
        }
        // They take the place of others that still wait.
        let mut i = 0;
        while i < self.count {
            let old = self.copies[i];
            if !old.meets(to, bytes) { i += 1; continue }
            self.count -= 1;
            self.copies[i] = self.copies[self.count];
            let (end, last) = (to + bytes, old.to + old.bytes);
            if old.to < to { self.add(Copy { bytes: to - old.to, ..old }); }
            if last > end { self.add(Copy { from: old.from + (end - old.to), to: end, bytes: last - end }); }
        }
        self.add(Copy { from, to, bytes });
        true
    }
    fn add(&mut self, copy: Copy) {
        self.copies[self.count] = copy;
        self.count += 1;
    }
    /// Makes this copy, in smaller pieces where the caller has not all of it
    /// together.
    fn make(&mut self, i: usize) {
        let Copy { from, to, bytes } = self.copies[i];
        self.count -= 1;
        self.copies[i] = self.copies[self.count];
        let (mut done, mut most) = (0, u32::MAX);
        while done < bytes {
            let (at, place) = (from + done, 0x0400_0000 + to + done);
            let n = if most == u32::MAX { bytes } else { (bytes - done).min(most - at%most).min(most - place%most) };
            let s = (self.read)(self.user, at, n);
            let d = if s.is_null() { core::ptr::null_mut() } else { self.write.map_or(core::ptr::null_mut(), |write| write(self.user, place, n)) };
            // (What reading gave may be gone once writing was asked for.)
            let s = if d.is_null() { s } else { (self.read)(self.user, at, n) };
            if s.is_null() || d.is_null() {
                if most == 16 { self.failed = true; return }
                most = if most == u32::MAX { 512 } else { 16 };
                continue
            }
            unsafe { core::ptr::copy_nonoverlapping(s, d, n as usize); }
            done += n;
        }
    }
    fn make_where(&mut self, needed: impl Fn(&Copy) -> bool) {
        let mut i = 0;
        while i < self.count { if needed(&self.copies[i]) { self.make(i); } else { i += 1; } }
    }
    /// Makes all that still wait, and says whether every copy was made.
    pub(crate) fn finish(&mut self) -> bool {
        self.make_where(|_| true);
        !self.failed
    }
    /// Has video memory hold what it should at these bytes.
    fn settle(&mut self, address: u32, bytes: u32) {
        match offset(address, bytes) {
            Some(at) => self.make_where(|copy| copy.meets(at, bytes)),
            None => self.make_where(|_| true),
        }
    }
}
/// Where in main memory the bytes at this address are, if they wait to be
/// copied from there. `user` is that of `read`.
pub(crate) fn source(user: *mut c_void, address: u32, bytes: u32) -> Option<u32> {
    let (later, at) = (unsafe { &*user.cast::<Later>() }, offset(address, bytes)?);
    later.copies[..later.count].iter().find(|copy| copy.to <= at && at + bytes <= copy.to + copy.bytes).map(|copy| copy.from + (at - copy.to))
}
fn in_vram(address: u32) -> bool { address & 0x3f80_0000 == 0x0400_0000 }

pub(crate) extern "C" fn read(user: *mut c_void, address: u32, bytes: u32) -> *const u8 {
    let later = unsafe { &mut *user.cast::<Later>() };
    if later.count != 0 && in_vram(address) {
        if let Some(at) = offset(address, bytes) {
            if let Some(copy) = later.copies[..later.count].iter().find(|copy| copy.to <= at && at + bytes <= copy.to + copy.bytes) {
                let there = (later.read)(later.user, copy.from + (at - copy.to), bytes);
                if !there.is_null() { return there }
            }
        }
        later.settle(address, bytes);
    }
    (later.read)(later.user, address, bytes)
}
pub(crate) extern "C" fn write(user: *mut c_void, address: u32, bytes: u32) -> *mut u8 {
    let later = unsafe { &mut *user.cast::<Later>() };
    let Some(write) = later.write else { return core::ptr::null_mut() };
    if later.count != 0 {
        if in_vram(address) { later.settle(address, bytes); }
        else { later.make_where(|copy| copy.from < address + bytes && address < copy.from + copy.bytes); }
    }
    write(later.user, address, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Main memory and video memory, the first in pages of 1024 bytes that
    /// don't follow each other.
    struct Memory { ram: Vec<u8>, vram: Vec<u8>, written: usize }
    extern "C" fn get(p: *mut c_void, address: u32, bytes: u32) -> *const u8 {
        let m = unsafe { &mut *p.cast::<Memory>() };
        let at = address as usize & 0x3f_ffff;
        if in_vram(address) { return m.vram[at..at + bytes as usize].as_ptr() }
        if at%1024 + bytes as usize > 1024 { core::ptr::null() } else { m.ram[at..at + bytes as usize].as_ptr() }
    }
    extern "C" fn put(p: *mut c_void, address: u32, bytes: u32) -> *mut u8 {
        let m = unsafe { &mut *p.cast::<Memory>() };
        let at = address as usize & 0x3f_ffff;
        m.written += bytes as usize;
        if in_vram(address) { m.vram[at..at + bytes as usize].as_mut_ptr() } else { m.ram[at..at + bytes as usize].as_mut_ptr() }
    }
    fn memory() -> Memory { Memory { ram: (0..0x4_0000u32).map(|i| (i.wrapping_mul(0x9e37_79b1) >> 23) as u8).collect(), vram: vec![0; VRAM as usize], written: 0 } }
    #[test]
    fn copies_that_nothing_reads_are_left_out() {
        let mut m = memory();
        let mut later = Later::new(get, Some(put), (&raw mut m).cast());
        for model in 0..20u32 {
            assert!(later.copy(0x0800_0000 + model*0x1000, 0x0410_0000, 0x1000));
            let there = read(later.user(), 0x0410_0010, 64);
            let (a, b) = unsafe { (core::slice::from_raw_parts(there, 64), core::slice::from_raw_parts(get((&raw mut m).cast(), 0x0800_0010 + model*0x1000, 64), 64)) };
            assert_eq!(a, b);
        }
        assert_eq!(m.written, 0);
        assert!(later.finish());
        assert_eq!(m.vram[0x10_0000..0x10_1000], m.ram[19*0x1000..20*0x1000]);
    }
    /// Whatever is copied, read and written in between, everything reads as if
    /// each copy had been made at once.
    #[test]
    fn copies_made_later_read_as_if_made_at_once() {
        let mut seed = 1u32;
        let mut next = |n: u32| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed%n };
        for _ in 0..300 {
            let (mut m, mut now) = (memory(), memory());
            let mut later = Later::new(get, Some(put), (&raw mut m).cast());
            for _ in 0..60 {
                let (at, bytes) = (next(0x4000), 1 + next(900));
                match next(8) {
                    0..=3 => {
                        let (from, bytes) = (next(0x3000) & !15 | at & 15, 1 + next(0x1800));
                        assert!(later.copy(0x0800_0000 + from, 0x0400_0000 + at, bytes));
                        for i in 0..bytes as usize { now.vram[at as usize + i] = now.ram[from as usize + i]; }
                    }
                    4 | 5 => {
                        let there = read(later.user(), 0x0400_0000 + at, bytes);
                        assert_eq!(unsafe { core::slice::from_raw_parts(there, bytes as usize) }, &now.vram[at as usize..][..bytes as usize]);
                    }
                    6 => {
                        unsafe { write(later.user(), 0x0400_0000 + at, bytes).write_bytes(7, bytes as usize) };
                        now.vram[at as usize..][..bytes as usize].fill(7);
                    }
                    _ => {
                        unsafe { write(later.user(), 0x0800_0000 + at, bytes).write_bytes(9, bytes as usize) };
                        now.ram[at as usize..][..bytes as usize].fill(9);
                    }
                }
            }
            assert!(later.finish());
            assert!(m.vram == now.vram && m.ram == now.ram);
        }
    }
}
