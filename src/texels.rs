// SPDX-License-Identifier: GPL-3.0-or-later
//! The GE's texture cache: 64 lines of 128 bytes, which keep what was read
//! until a list flushes them, however memory changes behind them.
use core::slice;
use crate::vram::{Host, VRAM};

#[derive(Clone,Copy)]
pub(crate) struct TextureCacheLine { pub valid: u128, pub bytes: [u8;128] }
impl TextureCacheLine { const EMPTY:Self=Self{valid:0,bytes:[0;128]}; }
const KINDS: usize = 256;
fn kind(line: u32) -> usize { (line>>7 ^ line>>15) as usize % KINDS }
/// How many reads the texture cache can be behind with.
const OWED: usize = 32;
/// No address: a line that holds nothing.
pub(crate) const NO_LINE:u32=u32::MAX;
pub(crate) struct TextureCache {
    pub cache: [TextureCacheLine;64],
    /// Which address each line holds, or `NO_LINE`, and when it was last
    /// used: apart from the bytes, as every read searches them.
    pub lines: [u32;64],
    pub used: [u32;64],
    tick: u32,
    /// The lines in the order of their last use, as a ring: the one used
    /// after and before each. After the one used last (`recent`) comes the
    /// one unused for longest.
    after: [u8;64],
    before: [u8;64],
    /// The line used last.
    recent: usize,
    /// How many lines hold an address of each kind (`kind`): most lines asked
    /// for are not there, which this tells without a look at all of them.
    kinds: [u8;KINDS],
    /// What the cache should have read since, for kept textures, whose
    /// bytes nothing read: address and length, the oldest first (`settle`).
    owed: [(u32,u32);OWED],
    pub owing: usize,
}
impl TextureCache {
    pub(crate) const fn new() -> Self {
        let (mut after, mut before) = ([0;64], [0;64]);
        let mut i = 0;
        while i < 64 { (after[i], before[i]) = ((i as u8+1)&63, (i as u8+63)&63); i += 1; }
        Self { cache: [TextureCacheLine::EMPTY;64], lines: [NO_LINE;64], used: [0;64], tick: 0, after, before, recent: 63, kinds: [0;KINDS], owed: [(0,0);OWED], owing: 0 }
    }
    pub(crate) fn flush(&mut self) { self.lines.fill(NO_LINE); self.used.fill(0); self.kinds.fill(0); self.tick = 0; self.owing = 0; }
    /// The slot that holds this line.
    fn find(&self, line: u32) -> Option<usize> {
        // Lines read in a row are often held in a row.
        let next = self.after[self.recent] as usize;
        if self.lines[next] == line { return Some(next) }
        if self.kinds[kind(line)] == 0 { return None }
        self.lines.iter().position(|&held| held == line)
    }
    /// Has a slot hold a line, or none.
    fn put(&mut self, slot: usize, line: u32) {
        let before = core::mem::replace(&mut self.lines[slot], line);
        if before != NO_LINE { self.kinds[kind(before)] -= 1; }
        if line != NO_LINE { self.kinds[kind(line)] += 1; }
    }
    /// Takes a slot out of the ring and puts it in behind another.
    fn follow(&mut self, slot: usize, other: usize) {
        if slot == other { return }
        let (before, after) = (self.before[slot], self.after[slot]);
        (self.after[before as usize], self.before[after as usize]) = (after, before);
        let after = self.after[other];
        (self.before[slot], self.after[slot]) = (other as u8, after);
        (self.after[other], self.before[after as usize]) = (slot as u8, slot as u8);
    }
    /// This slot is the one used last.
    fn renew(&mut self, slot: usize) {
        self.follow(slot, self.recent);
        self.recent = slot;
        self.tick = self.tick.wrapping_add(1);
        self.used[slot] = self.tick;
    }
    /// This slot is free, and the next one to take.
    fn free(&mut self, slot: usize) {
        self.put(slot, NO_LINE);
        self.used[slot] = 0;
        if slot == self.recent { self.recent = self.before[slot] as usize; } else { self.follow(slot, self.recent); }
    }
    /// Drops cached texture lines overlapping physical VRAM `[lo, hi)` so a
    /// self-aliasing draw re-decodes freshly written target bytes.
    pub(crate) fn invalidate_range(&mut self, lo: u32, hi: u32) {
        for slot in 0..64 {
            let line = self.lines[slot];
            if line != NO_LINE && line & 0x3f80_0000 == 0x0400_0000 {
                let off = line & (VRAM - 1);
                if off < hi && off + 128 > lo { self.free(slot); }
            }
        }
    }
    /// Has the texture cache hold what a kept texture was read from, as if it
    /// had been read again. Under a list memory changes only by a transfer,
    /// and video memory where a buffer is written back (`Vram`), so that much
    /// can wait: most lists flush the cache before.
    pub(crate) fn touch(&mut self, sources: &[(u32,u32)], host: &Host) {
        for &(address,len) in sources {
            let source = (Self::place(address),len);
            // Only its last read decides which lines stay.
            if let Some(i) = self.owed[..self.owing].iter().position(|&owed| owed == source) {
                self.owed.copy_within(i+1..self.owing,i);
                self.owing -= 1;
            } else if self.owing == OWED {
                let first = self.staying(OWED).0;
                self.owed.copy_within(first..,0);
                self.owing -= first;
                if first == 0 { self.settle(host); }
            }
            self.owed[self.owing] = source;
            self.owing += 1;
        }
    }
    /// Of a long row of reads only the last lines stay: 64, and two may share
    /// one where one texture or level ends and the next starts. The first of
    /// `owing` reads that leaves any, and how many lines of it to pass over.
    fn staying(&self, owing: usize) -> (usize,u32) {
        let mut first = owing;
        let mut lines = 0;
        while first > 0 && lines < 64+OWED as u32 {
            first -= 1;
            let (address,len) = self.owed[first];
            // Lines read again later count once, there.
            let again = self.owed[first+1..owing].iter().any(|&(at,other)| (at&!127) < address+len && address&!127 < at+other);
            if !again { lines += (address%128+len).div_ceil(128); }
        }
        (first, lines.saturating_sub(64+OWED as u32))
    }
    /// Whether any of these bytes are among what the cache is behind with.
    pub(crate) fn owes(&self, address: u32, bytes: u32) -> bool {
        let at = Self::place(address);
        self.owed[..self.owing].iter().any(|&(from,len)| from < at.saturating_add(bytes) && at < from.saturating_add(len))
    }
    /// Reads what the texture cache is behind with. To be called before the
    /// cache is used and before the memory behind it may change.
    pub(crate) fn settle(&mut self, host: &Host) {
        let owing = core::mem::take(&mut self.owing);
        if owing == 0 || self.settle_long(self.owed[owing-1], host) { return }
        let (first, mut skip) = self.staying(owing);
        for i in first..owing {
            let (address,len) = self.owed[i];
            let from = if skip == 0 { 0 } else { (skip*128-address%128).min(len) };
            skip = 0;
            let bytes = (host.read)(host.guest,address+from,len-from);
            if bytes.is_null() || from == len { continue }
            let mut out = [0;128];
            for part in unsafe { slice::from_raw_parts(bytes,(len-from) as usize) }.chunks(128).enumerate() {
                self.read(address+from+128*part.0 as u32,part.1,&mut out[..part.1.len()]);
            }
        }
    }
    /// The same after a read that leaves no line of any before it, and whether
    /// this was one: the cache then holds its last 64 lines, all as memory is.
    fn settle_long(&mut self, (address,len): (u32,u32), host: &Host) -> bool {
        const LINES: u32 = 64;
        if len < (LINES+1)*128 { return false }
        let last = (address+len-1)&!127;
        let first = last-(LINES-1)*128;
        let bytes = (host.read)(host.guest,first,address+len-first);
        if bytes.is_null() { return false }
        let bytes = unsafe { slice::from_raw_parts(bytes,(address+len-first) as usize) };
        // What follows it in its last line may have been read before.
        let mut end = self.lines.iter().position(|&line| line == last).map_or(TextureCacheLine::EMPTY, |slot| self.cache[slot]);
        let (whole, rest) = bytes.split_at((last-first) as usize);
        end.bytes[..rest.len()].copy_from_slice(rest);
        end.valid |= !0u128>>(128-rest.len());
        for (i, line) in whole.chunks_exact(128).enumerate() {
            self.cache[i].bytes.copy_from_slice(line);
            self.cache[i].valid = !0;
        }
        self.cache[LINES as usize-1] = end;
        self.kinds.fill(0);
        self.lines.fill(NO_LINE);
        for i in 0..LINES {
            self.put(i as usize, first+i*128);
            self.renew(i as usize);
        }
        true
    }
    /// These bytes of memory as the texture cache gives them: what a line
    /// already holds of them, however old, and the rest from memory.
    pub(crate) fn read(&mut self,address:u32,bytes:&[u8],out:&mut [u8]) {
        out.copy_from_slice(bytes);
        let mut i=0;
        // Of a long read that finds nothing here only the last lines stay.
        let end=address+bytes.len() as u32;
        if bytes.len()>65*128 && !self.lines.iter().fold(false,|held,&line| held | (line!=NO_LINE && line<end && line.wrapping_add(128)>address)) {
            i=((end-1&!127)-63*128-address) as usize;
        }
        while i<bytes.len() {
            let a=address+i as u32;
            let (base,from)=(a&!127,(a&127) as usize);
            let n=(128-from).min(bytes.len()-i);
            // The slot for this line, or else the one unused for longest; an
            // empty one has never been used.
            let slot=self.find(base).unwrap_or_else(|| {
                let slot=self.after[self.recent] as usize;
                self.put(slot,base);
                self.cache[slot].valid=0;
                slot
            });
            self.renew(slot);
            let line=&mut self.cache[slot];
            let wanted=(!0u128>>(128-n))<<from;
            let held=line.valid&wanted;
            if held==0 { line.bytes[from..from+n].copy_from_slice(&bytes[i..i+n]); }
            else if held==wanted { out[i..i+n].copy_from_slice(&line.bytes[from..from+n]); }
            else { for j in 0..n {
                if held>>(from+j)&1!=0 { out[i+j]=line.bytes[from+j]; } else { line.bytes[from+j]=bytes[i+j]; }
            } }
            line.valid|=wanted;
            i+=n;
        }
    }
    /// Where the texture cache and guest memory have this address.
    pub(crate) fn place(address: u32) -> u32 { if address < 0x0800_0000 { 0x0400_0000 | address&0x1f_ffff } else { address } }
}
