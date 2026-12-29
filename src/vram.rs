// SPDX-License-Identifier: GPL-3.0-or-later
//! Where the newest bytes of video memory are.
//!
//! The GE draws into video memory, and everything else (textures, palettes,
//! block transfers, the CPU, the display) reads and writes the same bytes. A
//! GPU backend draws into surfaces of its own instead, so each 128-byte block
//! of video memory is followed here: guest memory holds its newest bytes, or
//! one drawn buffer does. Before anything reads a block from guest memory the
//! buffer that holds it is written back, and before a draw touches a block of
//! a buffer that does not hold it, the buffer takes the bytes from guest
//! memory. Both go through the buffer's own pixel format, so a buffer read in
//! another format, at another stride or through another buffer that overlaps
//! it sees what a PSP has there.
use crate::{write_new, Raster, Surface, Vertex, Read, Write, Draw, texels::{TextureCache, NO_LINE}};
use core::ffi::c_void;
use core::simd::{num::SimdUint, u8x16};
use core::slice;

pub(crate) const VRAM: u32 = 0x20_0000;
const BLOCK: u32 = 128;
const BLOCKS: usize = (VRAM/BLOCK) as usize;
/// How many buffers are followed at once. One more gives up the place of the
/// one wanted longest ago, whose pixels go back to guest memory.
const MAX: usize = 32;
/// Set on a block whose buffer is newer than guest memory.
const NEWER: u8 = 0x80;
/// The most rows asked of the backend at once.
const STORE_ROWS: u32 = 512;

/// Blocks a buffer takes from another without guest memory.
struct Turned { from: usize, blocks: [u32;BLOCKS/32], first: usize, last: usize }
/// Rectangles on their way to the backend, all drawn alike. `at` gives the
/// texture coordinates of a pixel's corner.
struct Batch<'a, F> { draw: Draw, user: *mut c_void, raster: &'a Raster, at: F, vertices: [Vertex;192], count: usize }
impl<'a, F: Fn(u32,u32) -> (f32,f32)> Batch<'a, F> {
    fn new(draw: Draw, user: *mut c_void, raster: &'a Raster, at: F) -> Self {
        Self { draw, user, raster, at, vertices: [Vertex::default();192], count: 0 }
    }
    fn rect(&mut self, r: Rect) -> Result<(),i32> {
        let corner = |x: u32, y: u32| {
            let (u, v) = (self.at)(x, y);
            Vertex { x: x as f32, y: y as f32, rgba: !0, w: 1.0, q: 1.0, u, v, ..Vertex::default() }
        };
        let corners = [corner(r[0],r[1]), corner(r[2],r[1]), corner(r[0],r[3]), corner(r[2],r[1]), corner(r[2],r[3]), corner(r[0],r[3])];
        self.vertices[self.count..self.count+6].copy_from_slice(&corners);
        self.count += 6;
        if self.count == self.vertices.len() { self.send() } else { Ok(()) }
    }
    fn send(&mut self) -> Result<(),i32> {
        if self.count == 0 { return Ok(()) }
        let code = (self.draw)(self.user, self.vertices.as_ptr(), self.count as u32, core::ptr::null(), 0, self.raster);
        self.count = 0;
        if code == 0 { Ok(()) } else { Err(if code < 0 {code} else {-5}) }
    }
}

/// How many rows this wide are brought in from guest memory at once: a console
/// running a game has little memory left, so they take 112 KiB at most. That
/// is also what fits in a backend's queue of 256 KiB, with the draw's own.
fn strip(stride: u32) -> u32 { (28672/stride.max(1)).max(1) }

/// How video memory looks through its second and fourth mirror, the ones at
/// 0x04200000 and 0x04600000: each shows depth buffers in order, which the GE
/// stores shuffled, for a 16-bit and a 32-bit color buffer in turn. A byte at
/// an offset into the mirror is the one at `stored` of it, and 32 aligned
/// bytes stay together (pspautotests tests/gpu/ge/edramswizzle.cpp, recorded
/// on a PSP; ppsspp-ref GPU/Common/DepthSwizzle.h).
#[derive(Clone,Copy,PartialEq)]
pub(crate) struct Layout { turned: u32, by: u32, flipped: u32 }
impl Layout {
    const RUN: u32 = 32;
    /// For one value of sceGeEdramSetAddrTranslation: 0 or 0x200 to 0x1000.
    const fn new(translation: u32, wide: bool) -> Self {
        if translation == 0 { return Self { turned: if wide {0x600} else {0}, by: 1, flipped: 0x600 } }
        let bits = translation.ilog2()-5;
        Self { turned: if wide {translation-32} else {0}, by: bits-1, flipped: translation<<3 | 0x40 }
    }
    pub(crate) const fn stored(&self, offset: u32) -> u32 {
        let turned = offset & self.turned;
        ((offset & !self.turned) | (turned<<1 | turned>>self.by) & self.turned) ^ self.flipped
    }
    /// The offset that is stored at this one.
    const fn shown(&self, at: u32) -> u32 {
        let at = at ^ self.flipped;
        let turned = at & self.turned;
        (at & !self.turned) | (turned>>1 | turned<<self.by) & self.turned
    }
    /// The runs of these bytes: where each is and how long.
    pub(crate) fn runs(self, address: u32, bytes: u32) -> impl Iterator<Item=(u32,u32)> {
        let start = address & (VRAM-1);
        let mut done = 0;
        core::iter::from_fn(move || {
            let at = start+done;
            let size = (Self::RUN - at%Self::RUN).min(bytes-done);
            done += size;
            (size != 0).then(|| (0x0400_0000 | self.stored(at & (VRAM-1)), size))
        })
    }
}

/// What a backend does for this, as `GeBuffers` in the C interface.
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Buffers {
    pub(crate) reserve: extern "C" fn(*mut c_void, *const Surface) -> i32,
    pub(crate) store: extern "C" fn(*mut c_void, *const Surface, u32, u32, *mut *const u32, *mut u32) -> i32,
    pub(crate) forget: extern "C" fn(*mut c_void, *const Surface),
    pub(crate) depth: Option<extern "C" fn(*mut c_void, *const Surface, u32, *mut *const u32, *mut u32) -> i32>,
    pub(crate) texture: Option<extern "C" fn(*mut c_void, u32) -> i32>,
    pub(crate) aside: Option<extern "C" fn(*mut c_void, *const Surface) -> i32>,
    pub(crate) forget_depth: Option<extern "C" fn(*mut c_void, *const Surface) -> i32>,
    pub(crate) recasts: u32,
    pub(crate) mesh_held: Option<extern "C" fn(*mut c_void, u32) -> i32>,
    pub(crate) mesh_keep: Option<extern "C" fn(*mut c_void, u32, *const u8, u32, *const u16, u32) -> i32>,
}

/// The callbacks one submission came with.
#[derive(Clone,Copy)]
pub(crate) struct Host { pub read: Read, pub write: Option<Write>, pub draw: Option<Draw>, pub buffers: Option<Buffers>, pub user: *mut c_void,
    /// What `read` and `write` take, the backend's calls `user`.
    pub guest: *mut c_void }

/// A part of a buffer, in its pixels: left, top, and one past the right and
/// the bottom.
pub(crate) type Rect = [u32;4];
fn holds(outer: &Rect, inner: &Rect) -> bool {
    inner[0] >= outer[0] && inner[1] >= outer[1] && inner[2] <= outer[2] && inner[3] <= outer[3]
}
/// What to remember of two parts known to be a buffer's: both, where they grow
/// into each other as a list draws down the screen, or else the larger one. A
/// scene's small primitives come between its large ones.
fn joined(a: &Rect, b: &Rect) -> Rect {
    if a[0]==b[0] && a[2]==b[2] && b[1] <= a[3] && a[1] <= b[3] { return [a[0], a[1].min(b[1]), a[2], a[3].max(b[3])] }
    let area = |r: &Rect| (r[2]-r[0])*(r[3]-r[1]);
    if area(a) > area(b) { *a } else { *b }
}
/// The part known to be a buffer's, until something takes any of it.
#[derive(Clone,Copy)]
struct Known {
    part: Rect,
    /// How often something else was asked for since.
    missed: u32,
}
impl Known {
    const NONE: Self = Self { part: [0;4], missed: 0 };
    fn holds(&self, rect: &Rect) -> bool { holds(&self.part, rect) }
    /// Remembers this part too. After the second time, the fourth, the
    /// eighth and so on, all the rows around it that `settled` finds to be the
    /// buffer's as well: a scene's primitives are all over the screen, and
    /// looking at each one's rows costs more. The columns are those from
    /// `left` to `right` that the part's first row has: a game draws 480 of
    /// the 512 a buffer is wide.
    fn learn(&mut self, rect: &Rect, (mut left, mut right, height): (u32,u32,u32), mut settled: impl FnMut(u32,u32,u32) -> bool) {
        if self.part[2] == 0 { *self = Self { part: *rect, missed: 0 }; }
        else { self.part = joined(&self.part, rect); }
        self.missed += 1;
        if self.missed < 2 || !self.missed.is_power_of_two() || holds(&self.part, &[left,0,right,height]) { return }
        while right > rect[2] && !settled(rect[1], rect[0], right) { right = ((right-1) & !15).max(rect[2]); }
        while left < rect[0] && !settled(rect[1], left, rect[2]) { left = (left+16).min(rect[0]); }
        let mut row = |y: u32| settled(y, left, right);
        if !(rect[1]..rect[3]).all(&mut row) { return }
        let top = (0..rect[1]).rev().take_while(|&y| row(y)).last().unwrap_or(rect[1]);
        let bottom = (rect[3]..height).take_while(|&y| row(y)).last().map_or(rect[3], |y| y+1);
        self.part = joined(&self.part, &[left,top,right,bottom]);
    }
}

#[derive(Clone,Copy)]
struct Held {
    surface: Surface,
    live: bool,
    wanted: u32,
    /// The part known to be this buffer's, drawn into (0) or sampled (1).
    known: [Known;2],
    /// `Vram::reserves` when the backend last had this buffer's depth.
    settled: u32,
}
impl Held {
    const NONE: Self = Self { surface: Surface::NONE, live: false, wanted: 0, known: [Known::NONE;2], settled: 0 };
}

/// A depth buffer followed in guest memory: its entries in `sunk` are `i + 1`
/// when they match guest memory, or `(i + 1) | NEWER` when the backend holds
/// newer values.
#[derive(Clone,Copy)]
struct Deep {
    surface: Surface,
    live: bool,
    wanted: u32,
    layout: Layout,
    width: u32,
    height: u32,
    /// The part known to be this buffer's, written (0) or read (1).
    known: [Known;2],
}
impl Deep {
    const NONE: Self = Self { surface: Surface::NONE, live: false, wanted: 0, layout: Layout::new(0,false), width: 0, height: 0, known: [Known::NONE;2] };
}
/// Looks at the runs of a depth buffer's rows all at once. A layout shuffles
/// them within `size` bytes, so what a row has is a mask over so many.
struct Wanted {
    layout: Layout,
    size: u32,
    /// The span each mask was made for: rows repeat.
    made: [(u32,u32);4],
    /// For each run all bits or none, in the order they are stored.
    runs: [[u8;128];4],
    /// The same for blocks that have any of them.
    blocks: [[u8;32];4],
}
impl Wanted {
    fn new(layout: Layout) -> Self {
        let size = (((layout.turned | layout.flipped & 0x7ff)+1).next_power_of_two()).max(1024);
        Self { layout, size, made: [(0,0);4], runs: [[0;128];4], blocks: [[0;32];4] }
    }
    /// Whether the runs from one offset into video memory up to another are
    /// this depth buffer's (`mine`), and with `newer` also its alone and newer
    /// than guest memory. `renew`: where only that they are newer is missing,
    /// they are from now on.
    fn held(&mut self, sunk: &mut [u8;(VRAM/Layout::RUN) as usize], owners: &[u8;BLOCKS], from: u32, to: u32, mine: u8, newer: bool, renew: bool) -> bool {
        let mut from = from;
        while from < to {
            let piece = from & !(self.size-1);
            let end = to.min(piece + self.size);
            let part = (from-piece, end-piece);
            let at = (from/1024) as usize & 3;
            if self.made[at] != part {
                self.made[at] = part;
                (self.runs[at], self.blocks[at]) = ([0;128], [0;32]);
                for off in (part.0..part.1).step_by(Layout::RUN as usize) {
                    let run = ((self.layout.stored(off) & (self.size-1))/Layout::RUN) as usize;
                    self.runs[at][run] = !0;
                    self.blocks[at][run/4] = !0;
                }
            }
            let first = ((self.layout.stored(piece & (VRAM-1)) & !(self.size-1))/Layout::RUN) as usize;
            let count = (self.size/Layout::RUN) as usize;
            let entries = sunk[first..first+count].as_chunks_mut::<16>().0;
            let masks = self.runs[at].as_chunks::<16>().0;
            let (mut other, mut older) = (u8x16::splat(0), u8x16::splat(0));
            for (e, m) in entries.iter().zip(masks) {
                let (e, m) = (u8x16::from_array(*e), u8x16::from_array(*m));
                other |= (e ^ u8x16::splat(mine)) & m & u8x16::splat(!NEWER);
                older |= !e & m & u8x16::splat(NEWER);
            }
            if other.reduce_or() != 0 { return false }
            if newer {
                if owners[first/4..(first+count)/4].iter().zip(&self.blocks[at]).any(|(o, m)| o & m != 0) { return false }
                if older.reduce_or() != 0 {
                    if !renew { return false }
                    for (e, m) in entries.iter_mut().zip(masks) {
                        *e = (u8x16::from_array(*e) | u8x16::from_array(*m) & u8x16::splat(NEWER)).to_array();
                    }
                }
            }
            from = end;
        }
        true
    }
}
/// Whether any of these entries says that a buffer has newer bytes.
fn any_newer(entries: &[u8]) -> bool {
    let (words, rest) = entries.as_chunks::<16>();
    words.iter().any(|w| u8x16::from_array(*w).reduce_or() & NEWER != 0) || rest.iter().any(|e| e & NEWER != 0)
}
/// Depth dimensions allocated for a surface, matching `surfaces.c`.
fn depth_size(want: &Surface) -> (u32, u32) {
    (want.stride.max(want.depth_stride), if want.height > 272 || want.stride < 480 { want.height } else { 272 })
}
/// How many depth buffers are followed at once.
const DEEP: usize = 8;

pub(crate) struct Vram {
    /// For each 32 bytes, 0 for guest memory, `i + 1` if depth buffer `i`
    /// matches guest memory, or `(i + 1) | NEWER` if depth buffer `i` holds
    /// newer values. Dirty depth runs belong to no drawn colour buffer.
    sunk: [u8;(VRAM/Layout::RUN) as usize],
    deep: [Deep;DEEP],
    /// 0 for guest memory, or one more than the index of the buffer.
    owner: [u8;BLOCKS],
    held: [Held;MAX],
    clock: u32,
    /// The rows of the last buffers that turned out to have windows further
    /// down: given up for room, they come back as high as they were.
    tall: [Surface;4],
    /// Counts the times blocks were taken from a buffer.
    epoch: u32,
    /// What sceGeEdramSetAddrTranslation last set.
    translation: u32,
    /// How often the backend was asked for room: each time it may have given
    /// up the depth behind another buffer.
    reserves: u32,
    /// Counts the times what guest memory holds here changed, and what it was
    /// the last time for each `Self::PIECE`.
    written: u32,
    pieces: [u32;(VRAM/Vram::PIECE) as usize],
    /// Counts the times a buffer took blocks, from guest memory or another.
    claims: u32,
    /// What `sampled` answered, by its arguments, with the epoch and the
    /// claims at the time: most textures are asked for at every draw. Only
    /// where at most one buffer had any of its pixels, as among several the
    /// one used last counts.
    answers: [core::cell::Cell<(([u32;4],u32,u32),Option<(usize,u32,u32)>)>;16],
    /// Here because it has to have read what it is behind with before any of
    /// this memory changes.
    pub(crate) texels: TextureCache,
}

impl Surface {
    pub(crate) const NONE: Self = Self { address:0, stride:0, format:0, width:0, height:0, depth:0, depth_stride:0 };
    /// The `depth` of a buffer that no draw has used depth with.
    const NO_DEPTH: u32 = !0;
    fn bpp(&self) -> u32 { if self.format==3 {4} else {2} }
    fn offset(&self) -> u32 { self.address & (VRAM-1) }
    fn pitch(&self) -> u32 { self.stride*self.bpp() }
    /// Whether any byte of video memory is in both.
    pub(crate) fn shares(&self, other: &Surface) -> bool {
        self.offset() < other.offset() + other.pitch()*other.height && other.offset() < self.offset() + self.pitch()*self.height
    }
    fn same(&self, other: &Surface) -> bool {
        self.address==other.address && self.stride==other.stride && self.format==other.format
    }
}

/// A pixel as the GE stores it in a buffer of this format.
#[inline(always)]
fn encode(format: u32, p: u32) -> u32 {
    let (r,g,b,a) = (p&255, p>>8&255, p>>16&255, p>>24);
    match format {
        0 => r>>3 | (g>>2)<<5 | (b>>3)<<11,
        1 => r>>3 | (g>>3)<<5 | (b>>3)<<10 | (a>>7)<<15,
        2 => r>>4 | (g>>4)<<4 | (b>>4)<<8 | (a>>4)<<12,
        _ => p,
    }
}
/// Copies pixels out of the backend's memory, which may be uncached: a console
/// reads that 64 bytes at a time about five times as fast as by the word.
///
/// # Safety
/// As `copy_from_nonoverlapping`.
unsafe fn copy_out(from: *const u32, to: &mut [u32]) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "arm")]
    while done+16 <= to.len() {
        unsafe {
            core::arch::asm!(".fpu neon", "vldmia {from}, {{d0-d7}}", "vstmia {to}, {{d0-d7}}",
                from = in(reg) from.add(done), to = in(reg) to.as_mut_ptr().add(done),
                out("d0") _, out("d1") _, out("d2") _, out("d3") _, out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                options(nostack, preserves_flags));
        }
        done += 16;
    }
    for (i, to) in to.iter_mut().enumerate().skip(done) { *to = unsafe { from.add(i).read() }; }
}
/// A run of pixels stored so.
fn encode_run(format: u32, pixels: &[u32], out: &mut [u8]) {
    #[inline(always)]
    fn narrow(format: u32, pixels: &[u32], out: &mut [u8]) {
        for (to, &p) in out.as_chunks_mut::<2>().0.iter_mut().zip(pixels) { *to = (encode(format, p) as u16).to_le_bytes(); }
    }
    match format {
        0 => narrow(0, pixels, out),
        1 => narrow(1, pixels, out),
        2 => narrow(2, pixels, out),
        _ => for (to, &p) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixels) { *to = p.to_le_bytes(); },
    }
}
/// And back, as the GE expands it.
fn decode_run(format: u32, stored: &[u8], out: &mut [u32]) {
    #[inline(always)]
    fn wide(format: u32, stored: &[u8], out: &mut [u32]) {
        for (to, &v) in out.iter_mut().zip(stored.as_chunks::<2>().0) { *to = decode(format, u16::from_le_bytes(v) as u32); }
    }
    match format {
        0 => wide(0, stored, out),
        1 => wide(1, stored, out),
        2 => wide(2, stored, out),
        _ => for (to, &v) in out.iter_mut().zip(stored.as_chunks::<4>().0) { *to = u32::from_le_bytes(v); },
    }
}
#[inline(always)]
fn decode(format: u32, v: u32) -> u32 {
    let five = |v: u32| (v&31)<<3 | (v&31)>>2;
    match format {
        0 => five(v) | ((v>>5&63)<<2 | (v>>5&63)>>4)<<8 | five(v>>11)<<16 | 0xff00_0000,
        1 => five(v) | five(v>>5)<<8 | five(v>>10)<<16 | (if v&0x8000!=0 {0xff00_0000} else {0}),
        2 => (v&15)*17 | (v>>4&15)*17<<8 | (v>>8&15)*17<<16 | (v>>12&15)*17<<24,
        _ => v,
    }
}

impl Vram {
    /// # Safety
    /// `at` is room for one. (None has anything to drop.)
    pub(crate) unsafe fn write_new(at: *mut Self) {
        write_new!(at, Vram { sunk: [0;(VRAM/Layout::RUN) as usize], deep: [Deep::NONE;DEEP], owner: [0;BLOCKS], held: [Held::NONE;MAX], tall: [Surface::NONE;4], clock: 0, epoch: 1, translation: 0x400, reserves: 0, written: 0, pieces: [0;(VRAM/Vram::PIECE) as usize], claims: 0, answers: [const { core::cell::Cell::new((([!0;4],0,0),None)) };16], texels: TextureCache::new() });
    }
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        let mut vram = core::mem::MaybeUninit::uninit();
        unsafe { Self::write_new(vram.as_mut_ptr()); vram.assume_init() }
    }

    pub(crate) fn written(&self) -> u32 { self.written }
    /// The layouts shuffle memory within pieces of this size.
    const PIECE: u32 = 0x1_0000;
    /// The pieces these bytes touch, from an offset into video memory and
    /// around its end.
    fn pieces(offset: u32, bytes: u32) -> impl Iterator<Item=usize> {
        let first = offset/Self::PIECE;
        let count = if bytes == 0 { 0 } else { ((offset + bytes.min(VRAM) - 1)/Self::PIECE - first + 1).min(VRAM/Self::PIECE) };
        (first..first + count).map(|piece| (piece%(VRAM/Self::PIECE)) as usize)
    }
    /// Guest memory changes from this offset on.
    pub(crate) fn note_written(&mut self, offset: u32, bytes: u32) {
        self.written = self.written.wrapping_add(1);
        for piece in Self::pieces(offset, bytes) { self.pieces[piece] = self.written; }
    }
    /// Whether it may have changed at this address since `written` was `then`.
    pub(crate) fn written_since(&self, address: u32, bytes: u32, then: u32) -> bool {
        then != self.written && Self::pieces(address & (VRAM-1), bytes).any(|piece| self.pieces[piece].wrapping_sub(then) as i32 > 0)
    }
    pub(crate) fn translate(&mut self, translation: u32) -> Result<(),i32> {
        if !matches!(translation, 0 | 0x200 | 0x400 | 0x800 | 0x1000) { return Err(-1) }
        self.translation = translation;
        Ok(())
    }
    /// The layout this address shows video memory in, if not as it is.
    pub(crate) fn layout(&self, address: u32) -> Option<Layout> {
        (address & 0x3fa0_0000 == 0x0420_0000).then(|| Layout::new(self.translation, address & 0x40_0000 != 0))
    }
    /// Where the bytes at an address are, up to the end of their 32 aligned
    /// ones.
    pub(crate) fn place(&self, address: u32) -> u32 {
        self.layout(address).map_or(address, |l| 0x0400_0000 | l.stored(address & (VRAM-1)))
    }

    /// The blocks these bytes touch, from an offset into video memory.
    fn blocks(offset: u32, bytes: u32) -> core::ops::Range<usize> {
        let end = (offset + bytes).min(VRAM);
        (offset/BLOCK) as usize..end.div_ceil(BLOCK) as usize
    }

    fn find(&self, want: &Surface) -> Option<usize> {
        self.held.iter().position(|h| h.live && h.surface.same(want))
    }

    /// The buffer a draw goes to, held from now on. `deep`: the draw tests or
    /// writes depth; without that the buffer keeps the depth it has, if any.
    pub(crate) fn target(&mut self, host: &Host, want: &Surface, deep: bool) -> Result<usize,i32> {
        self.clock = self.clock.wrapping_add(1);
        let found = self.find(want);
        let mut want = *want;
        if !deep {
            (want.depth, want.depth_stride) = found.map_or((Surface::NO_DEPTH, 0), |i| (self.held[i].surface.depth, self.held[i].surface.depth_stride));
        }
        let want = &want;
        let index = match found {
            // A region taller than the one before needs a taller surface.
            Some(i) if self.held[i].surface.height >= want.height => {
                // Another depth buffer needs a surface too.
                let s = &mut self.held[i].surface;
                let moved = (s.depth, s.depth_stride) != (want.depth, want.depth_stride);
                (s.depth, s.depth_stride) = (want.depth, want.depth_stride);
                let s = *s;
                if moved || deep && self.held[i].settled != self.reserves {
                    self.held[i].wanted = self.clock;
                    self.evict_matching_depth(host, &s)?;
                    self.reserve(host, &s, Some(i))?;
                }
                i
            }
            found => {
                let mut want = *want;
                if let Some(i) = found {
                    self.evict(host, i)?;
                    let place = self.tall.iter().position(|s| s.same(&want)).unwrap_or(3);
                    self.tall[..=place].rotate_right(1);
                    self.tall[0] = want;
                } else if let Some(s) = self.tall.iter().find(|s| s.same(&want)) {
                    want.height = want.height.max(s.height);
                }
                let want = &want;
                let free = match self.held.iter().position(|h| !h.live) {
                    Some(i) => i,
                    None => self.evict_oldest(host)?,
                };
                self.evict_matching_depth(host, want)?;
                self.reserve(host, want, None)?;
                self.held[free] = Held { surface: *want, live: true, settled: self.reserves, ..Held::NONE };
                free
            }
        };
        self.held[index].wanted = self.clock;
        Ok(index)
    }
    /// The buffer whose rows this one starts inside of, as high as it has to
    /// be for the row `bottom` of this one, and the column and row where: games
    /// draw the steps of a glow into windows of one buffer, each with an
    /// address of its own. As one buffer they need its room once, and what one
    /// takes from another is never read back.
    pub(crate) fn window(&self, want: &Surface, bottom: u32) -> Option<(Surface,u32,u32)> {
        let mut found: Option<(Surface,u32,u32)> = None;
        for h in self.held.iter().filter(|h| h.live && h.surface.stride == want.stride && h.surface.format == want.format) {
            let s = &h.surface;
            let Some(from) = want.offset().checked_sub(s.offset()) else { continue };
            // A screen, which has depth of its own, stays by itself.
            if from == 0 { if s.depth != Surface::NO_DEPTH { return None } continue }
            let (row, column) = (from/s.pitch(), from%s.pitch()/s.bpp());
            let height = (row + bottom + 1).min((VRAM - s.offset())/s.pitch());
            if row >= height || height > s.height + 128 || found.is_some_and(|(other,..)| s.offset() >= other.offset()) { continue }
            if self.layout(want.address).is_some() || self.layout(s.address).is_some() { continue }
            found = Some((Surface { height: s.height.max(height), ..*s }, column, row));
        }
        found
    }
    /// Has the backend make room for a buffer, giving up others until it can.
    fn reserve(&mut self, host: &Host, want: &Surface, keep: Option<usize>) -> Result<(),i32> {
        let Some(b) = host.buffers else { return Ok(()) };
        loop {
            let code = (b.reserve)(host.user, want);
            self.reserves = self.reserves.wrapping_add(1);
            if code == 0 {
                if let Some(i) = keep { self.held[i].settled = self.reserves; }
                return Ok(())
            }
            if code < 0 { return Err(code) }
            self.make_room(host, keep, want)?;
        }
    }
    /// Has the backend make room for a copy of a buffer that is about to be
    /// sampled and drawn into, giving up others until it can.
    pub(crate) fn reserve_aside(&mut self, host: &Host, index: usize) -> Result<(),i32> {
        let Some(aside) = host.buffers.and_then(|b| b.aside) else { return Ok(()) };
        self.held[index].wanted = self.clock;
        loop {
            let code = aside(host.user, &self.held[index].surface);
            // It may have given up depth another buffer goes on with.
            self.reserves = self.reserves.wrapping_add(1);
            self.held[index].settled = self.reserves;
            if code <= 0 { return if code == 0 { Ok(()) } else { Err(code) } }
            let of = self.held[index].surface;
            self.make_room(host, Some(index), &of)?;
        }
    }
    /// Gives up the pixels or the depth used longest ago, back in guest
    /// memory, but neither the buffer `keep` nor the depth of `want`.
    fn make_room(&mut self, host: &Host, keep: Option<usize>, want: &Surface) -> Result<(),i32> {
        let age = |wanted: u32| self.clock.wrapping_sub(wanted);
        // One that memory has all the pixels of goes first: the CPU waits for
        // the GPU to read the others.
        let mut newer = [false;MAX];
        for owner in &self.owner { if owner & NEWER != 0 { newer[(owner & !NEWER) as usize-1] = true; } }
        let color = (0..MAX).filter(|&i| self.held[i].live && Some(i) != keep)
            .map(|i| (if newer[i] { age(self.held[i].wanted) } else { u32::MAX }, i)).max();
        let forget = host.buffers.and_then(|b| b.forget_depth);
        let depth = (0..DEEP).filter(|&i| {
            let d = &self.deep[i];
            forget.is_some() && d.live && (d.surface.depth, d.surface.depth_stride) != (want.depth, want.depth_stride)
        }).map(|i| (age(self.deep[i].wanted), i)).max();
        match (color, depth) {
            (Some((age, i)), depth) if depth.is_none_or(|(older, _)| age >= older) => self.evict(host, i),
            (_, Some((_, i))) => self.forget_depth(host, i),
            // Depth that no draw has claimed any of.
            _ => match forget.map_or(0, |forget| forget(host.user, core::ptr::null())) {
                0 => Err(-25),
                code => if code < 0 { Err(code) } else { Ok(()) },
            }
        }
    }
    /// Drops a tracked depth buffer and the backend's surface behind it.
    fn forget_depth(&mut self, host: &Host, index: usize) -> Result<(),i32> {
        self.evict_depth(host, index)?;
        let code = host.buffers.and_then(|b| b.forget_depth).map_or(0, |forget| forget(host.user, &self.deep[index].surface));
        if code < 0 { Err(code) } else { Ok(()) }
    }
    /// A draw samples this buffer: it is not the one to give up next.
    pub(crate) fn touch(&mut self, index: usize) { self.held[index].wanted = self.clock; }
    pub(crate) fn surface(&self, index: usize) -> Surface { self.held[index].surface }

    /// Has a buffer hold a screen's newest pixels from this address on.
    pub(crate) fn show(&mut self, host: &Host, address: u32, stride: u32, format: u32) -> Result<(),i32> {
        let mut want = Surface { address, stride, format, width: stride.min(480), height: 272, ..Surface::NONE };
        // One drawn into is named as its draws name it.
        if let Some(h) = self.held.iter().find(|h| h.live && h.surface.offset() == want.offset() && (h.surface.stride, h.surface.format) == (stride, format)) {
            want.address = h.surface.address;
        }
        want.height = want.height.min((VRAM-want.offset())/want.pitch()).max(1);
        let index = self.target(host, &want, false)?;
        self.claim(host, index, [0, 0, want.width, want.height], false)
    }

    fn evict_oldest(&mut self, host: &Host) -> Result<usize,i32> {
        let oldest = (0..MAX).filter(|&i| self.held[i].live)
            .min_by_key(|&i| self.held[i].wanted.wrapping_sub(self.clock.wrapping_add(1))).ok_or(-25)?;
        self.evict(host, oldest)?;
        Ok(oldest)
    }

    /// Something else has taken blocks from these buffers (a bit for each) or
    /// runs from these depth buffers.
    fn lose(&mut self, colours: u32, depths: u8) {
        if colours != 0 { self.epoch = self.epoch.wrapping_add(1); }
        for i in (0..MAX).filter(|i| colours>>i&1 != 0) { self.held[i].known = [Known::NONE;2]; }
        for i in (0..DEEP).filter(|i| depths>>i&1 != 0) { self.deep[i].known = [Known::NONE;2]; }
    }

    /// Gives up a buffer, its pixels back in guest memory.
    fn evict(&mut self, host: &Host, index: usize) -> Result<(),i32> {
        let s = self.held[index].surface;
        self.store(host, index)?;
        let mine = index as u8+1;
        for owner in &mut self.owner { if *owner & !NEWER == mine { *owner = 0; } }
        self.held[index].live = false;
        self.lose(1 << index, 0);
        if let Some(b) = host.buffers { (b.forget)(host.user, &s); }
        Ok(())
    }

    /// Whether a depth buffer has newer values for any of these blocks.
    fn deeper(&self, range: core::ops::Range<usize>) -> bool {
        any_newer(&self.sunk[range.start*4..range.end*4])
    }
    /// Writes back every depth buffer that has newer values in these blocks,
    /// and all it has: one reading brings the whole of it.
    fn surface_depth(&mut self, host: &Host, range: core::ops::Range<usize>) -> Result<(),i32> {
        for run in range.start*4..range.end*4 {
            let s = self.sunk[run];
            if s & NEWER != 0 { self.store_depth(host, (s & !NEWER) as usize - 1)?; }
        }
        Ok(())
    }
    fn store_depth(&mut self, host: &Host, index: usize) -> Result<(),i32> {
        self.texels.settle(host);
        let Deep { surface: s, layout, height, .. } = self.deep[index];
        let mine = index as u8 + 1;
        let dirty = mine | NEWER;
        let (base, pitch) = (s.depth & (VRAM-1), s.depth_stride*2);
        // Where a byte of memory lies in the buffer.
        let offset = |at: u32| layout.shown(at).wrapping_sub(base) & (VRAM-1);
        let shift = pitch.is_power_of_two().then(|| pitch.trailing_zeros());
        let pixel = |at: u32| {
            let offset = offset(at);
            match shift {
                Some(shift) => ((offset & (pitch-1))/2, offset>>shift),
                None => (offset%pitch/2, offset/pitch),
            }
        };
        let (first, last) = (base & !(Self::PIECE-1), (base + pitch*height).next_multiple_of(Self::PIECE));
        let all = if last > VRAM { 0..self.sunk.len() } else { (first/Layout::RUN) as usize..(last/Layout::RUN) as usize };
        const PART: usize = 16;
        let mut furthest = None;
        for (part, entries) in self.sunk[all.clone()].as_chunks::<PART>().0.iter().enumerate() {
            if !any_newer(entries) { continue }
            for (i, _) in entries.iter().enumerate().filter(|(_,&s)| s == dirty) {
                let at = (all.start + part*PART + i) as u32*Layout::RUN;
                for offset in [offset(at), offset(at + Layout::RUN-1)] {
                    if offset < STORE_ROWS*pitch { furthest = furthest.max(Some(offset)); }
                }
            }
        }
        let Some(furthest) = furthest else { return Ok(()) };
        let rows = furthest/pitch + 1;
        let (mut values, mut across) = (core::ptr::null::<u32>(), 0u32);
        let held = match host.buffers.and_then(|b| b.depth) {
            Some(depth) => (depth)(host.user, &s, rows, &mut values, &mut across),
            None => 0,
        };
        if held < 0 { return Err(held) }
        let held = if values.is_null() { 0 } else { (held as u32).min(rows) };
        let mut run = all.start;
        while run < all.end {
            if run%PART == 0 && !any_newer(&self.sunk[run..run+PART]) { run += PART; continue }
            if self.sunk[run] != dirty { run += 1; continue }
            // As many as follow, up to 1 KiB.
            let most = (run + 32) & !31;
            let count = self.sunk[run..most].iter().take_while(|&&s| s == dirty).count();
            let from = run as u32*Layout::RUN;
            let out = match host.write {
                Some(write) if held != 0 => {
                    let out = write(host.guest, 0x0400_0000 + from, count as u32*Layout::RUN);
                    if out.is_null() { return Err(-3) }
                    out
                }
                _ => core::ptr::null_mut(),
            };
            for i in 0..count {
                let mut clean = held != 0;
                let at = from + i as u32*Layout::RUN;
                if !out.is_null() {
                    let out = unsafe { out.add(i*Layout::RUN as usize) };
                    // Read at once where the buffer has them side by side, as it
                    // does unless a row ends among them.
                    const VALUES: usize = (Layout::RUN/2) as usize;
                    let (x, y) = pixel(at);
                    if y < held && x + VALUES as u32 <= across.min(s.depth_stride) {
                        let mut row = [0u32;VALUES];
                        unsafe { copy_out(values.add((y*across+x) as usize), &mut row); }
                        let out = unsafe { &mut *out.cast::<[[u8;2];VALUES]>() };
                        for (to, value) in out.iter_mut().zip(row) { *to = (value as u16).to_le_bytes(); }
                    } else {
                        for byte in (0..Layout::RUN).step_by(2) {
                            let (x, y) = pixel(at+byte);
                            if y >= held || x >= across { clean = false; continue }
                            let value = unsafe { values.add((y*across+x) as usize).read() } as u16;
                            unsafe { out.add(byte as usize).cast::<[u8;2]>().write(value.to_le_bytes()); }
                        }
                    }
                }
                self.sunk[run+i] = if clean { mine } else { 0 };
            }
            run += count;
        }
        self.note_written(first, last - first);
        self.lose(0, 1 << index);
        Ok(())
    }
    /// Drops a tracked depth buffer after writing back anything newer.
    fn evict_depth(&mut self, host: &Host, index: usize) -> Result<(),i32> {
        self.store_depth(host, index)?;
        let mine = index as u8 + 1;
        for sunk in &mut self.sunk { if *sunk & !NEWER == mine { *sunk = 0; } }
        self.deep[index].live = false;
        self.lose(0, 1 << index);
        Ok(())
    }
    /// If `surfaces.c` is about to reallocate a depth buffer because the new
    /// target needs a larger one, write it back and stop tracking it first.
    fn evict_matching_depth(&mut self, host: &Host, want: &Surface) -> Result<(),i32> {
        if want.depth_stride == 0 { return Ok(()) }
        let (w, h) = depth_size(want);
        if let Some(i) = self.deep.iter().position(|d| d.live && (d.surface.depth, d.surface.depth_stride) == (want.depth, want.depth_stride) && (d.width < w || d.height < h)) {
            self.evict_depth(host, i)?;
        }
        Ok(())
    }

    /// Makes a depth buffer hold guest memory's newest values for this part of
    /// it before a draw reads (`!writes`) or writes (`writes`) depth.
    /// `overwrite` says the draw unconditionally overwrites every pixel in
    /// `rect`, so completely covered 32-byte runs need not be loaded first.
    pub(crate) fn claim_depth(&mut self, host: &Host, target: &Surface, rect: Rect, writes: bool, overwrite: bool) -> Result<(),i32> {
        if target.depth_stride == 0 || host.buffers.is_none_or(|b| b.depth.is_none()) { return Ok(()) }
        let cols = target.depth_stride.min(target.stride);
        let rect = [rect[0].min(cols), rect[1].min(target.height), rect[2].min(cols), rect[3].min(target.height)];
        if rect[0] >= rect[2] || rect[1] >= rect[3] { return Ok(()) }
        self.clock = self.clock.wrapping_add(1);
        let layout = Layout::new(self.translation, target.format == 3);
        let (dw, dh) = depth_size(target);
        let found = self.deep.iter().position(|d| d.live && (d.surface.depth, d.surface.depth_stride) == (target.depth, target.depth_stride));
        let index = match found {
            Some(i) => {
                // The same values in another order.
                if self.deep[i].layout != layout {
                    self.evict_depth(host, i)?;
                    self.deep[i] = Deep { surface: *target, live: true, layout, width: dw, height: dh, ..Deep::NONE };
                }
                i
            }
            None => {
                let i = self.deep.iter().position(|d| !d.live).unwrap_or_else(|| (0..DEEP)
                    .min_by_key(|&i| self.deep[i].wanted.wrapping_sub(self.clock)).unwrap_or(0));
                if self.deep[i].live { self.forget_depth(host, i)?; }
                self.deep[i] = Deep { surface: *target, live: true, layout, width: dw, height: dh, ..Deep::NONE };
                i
            }
        };
        let deep = &mut self.deep[index];
        (deep.surface, deep.wanted) = (*target, self.clock);
        deep.width = deep.width.max(dw);
        deep.height = deep.height.max(dh);
        if deep.known[0].holds(&rect) { return Ok(()) }
        if !writes && deep.known[1].holds(&rect) { return Ok(()) }
        let mine = index as u8 + 1;
        let (base, pitch) = (target.depth & (VRAM-1), target.depth_stride*2);
        let mut dirty_depths = 0u8;
        let mut dirty_owners = 0u32;
        let mut wanted = Wanted::new(layout);
        let span = |y: u32, left: u32, right: u32| {
            let row_base = base + y*pitch;
            ((row_base + left*2) & !(Layout::RUN-1), (row_base + right*2).next_multiple_of(Layout::RUN))
        };
        // The rows that are not all as they have to be yet.
        let mut rows = [0u32;(STORE_ROWS/32) as usize];
        let tall = rect[3] > STORE_ROWS;
        for y in rect[1]..rect[3] {
            let (from, to) = span(y, rect[0], rect[2]);
            if !tall {
                if wanted.held(&mut self.sunk, &self.owner, from, to, mine, writes, writes) { continue }
                rows[(y/32) as usize] |= 1 << (y%32);
            }
            let mut off = from;
            while off < to {
                let at = layout.stored(off & (VRAM-1));
                let run = (at/Layout::RUN) as usize;
                let s = self.sunk[run];
                if s & NEWER != 0 && s & !NEWER != mine {
                    dirty_depths |= 1 << ((s & !NEWER) - 1);
                }
                let block = (at/BLOCK) as usize;
                let owner = self.owner[block];
                if owner & NEWER != 0 && (writes || s & !NEWER != mine) {
                    dirty_owners |= 1u32 << ((owner & !NEWER) - 1);
                }
                off += Layout::RUN;
            }
        }
        for d in 0..DEEP {
            if dirty_depths & (1 << d) != 0 { self.store_depth(host, d)?; }
        }
        for c in 0..MAX {
            if dirty_owners & (1u32 << c) != 0 { self.store(host, c)?; }
        }
        let mut missing = [0u32; (VRAM/Layout::RUN/32) as usize];
        let (mut first_row, mut last_row) = (u32::MAX, 0u32);
        let (mut colours, mut depths) = (0u32, 0u8);
        for y in rect[1]..rect[3] {
            if !tall && rows[(y/32) as usize]>>(y%32)&1 == 0 { continue }
            let row_base = base + y*pitch;
            let (from, to) = span(y, rect[0], rect[2]);
            let mut off = from;
            while off < to {
                let at = layout.stored(off & (VRAM-1));
                let run = (at/Layout::RUN) as usize;
                if writes {
                    let block = (at/BLOCK) as usize;
                    let owner = self.owner[block] & !NEWER;
                    if owner != 0 { self.owner[block] = 0; colours |= 1 << (owner-1); }
                }
                if self.sunk[run] & !NEWER != mine {
                    let other = self.sunk[run] & !NEWER;
                    if other != 0 { depths |= 1 << (other-1); }
                    let full = overwrite && off >= row_base + rect[0]*2 && off + Layout::RUN <= row_base + rect[2]*2;
                    if !full {
                        missing[run/32] |= 1 << (run%32);
                        first_row = first_row.min(y);
                        last_row = last_row.max(y);
                    }
                    self.sunk[run] = mine;
                }
                if writes { self.sunk[run] |= NEWER; }
                off += Layout::RUN;
            }
        }
        self.lose(colours, depths);
        let (sunk, owners) = (&mut self.sunk, &self.owner);
        self.deep[index].known[(!writes) as usize].learn(&rect, (0, rect[2].max(target.width.min(cols)), target.height), |y, left, right| {
            let (from, to) = span(y, left, right);
            wanted.held(sunk, owners, from, to, mine, writes, false)
        });
        if first_row != u32::MAX {
            self.load_depth(host, target, layout, &missing, first_row, last_row, cols)?;
        }
        Ok(())
    }

    /// Uploads missing 16-bit GE depth runs from guest VRAM into the backend's
    /// depth surface without modifying colour pixels.
    fn load_depth(&mut self, host: &Host, target: &Surface, layout: Layout,
        missing: &[u32; (VRAM/Layout::RUN/32) as usize], first_row: u32, last_row: u32, cols: u32) -> Result<(),i32> {
        let mut row = first_row;
        while row <= last_row {
            let last = last_row.min(row + strip(cols.div_ceil(8)*8) - 1);
            self.load_depth_rows(host, target, layout, missing, row, last, cols)?;
            row = last + 1;
        }
        Ok(())
    }
    fn load_depth_rows(&mut self, host: &Host, target: &Surface, layout: Layout,
        missing: &[u32; (VRAM/Layout::RUN/32) as usize], first_row: u32, last_row: u32, cols: u32) -> Result<(),i32> {
        let Some(draw) = host.draw else { return Err(-25) };
        let tex_w = cols.div_ceil(8)*8;
        let rows = last_row - first_row + 1;
        let count = (tex_w*rows) as usize;
        let texels = unsafe { crate::malloc(count*4).cast::<u32>() };
        if texels.is_null() { return Err(-6) }
        let result = (|| {
            unsafe { texels.write_bytes(0, count); }
            let (base, pitch) = (target.depth & (VRAM-1), target.depth_stride*2);
            let raster = Raster::load_depth(target, texels.cast(), tex_w, rows);
            let mut batch = Batch::new(draw, host.user, &raster, |x, y| (x as f32/tex_w as f32, (y-first_row) as f32/rows as f32));
            let mut open: [Rect;16] = [[0;4];16];
            let mut opened = 0;
            for y in first_row..=last_row {
                let row_base = base + y*pitch;
                let row_end = row_base + cols*2;
                let mut runs: [(u32,u32);16] = [(0,0);16];
                let mut found = 0;
                let mut off = row_base & !(Layout::RUN-1);
                while off < row_end {
                    let at = layout.stored(off & (VRAM-1));
                    let run = (at/Layout::RUN) as usize;
                    if missing[run/32]>>(run%32)&1 != 0 {
                        let guest = (host.read)(host.guest, 0x0400_0000 + at, Layout::RUN);
                        if guest.is_null() { return Err(-3) }
                        let src = unsafe { slice::from_raw_parts(guest, Layout::RUN as usize) };
                        for b in (0..Layout::RUN).step_by(2) {
                            let pos = off + b;
                            if pos < row_base || pos >= row_end { continue }
                            let x = (pos - row_base)/2;
                            let z = u16::from_le_bytes([src[b as usize], src[b as usize + 1]]);
                            unsafe { texels.add(((y-first_row)*tex_w + x) as usize).write(z as u32); }
                        }
                        let x0 = (off.max(row_base) - row_base)/2;
                        let x1 = ((off + Layout::RUN).min(row_end) - row_base)/2;
                        if found > 0 && (runs[found-1].1 == x0 || found == runs.len()) { runs[found-1].1 = x1; }
                        else { runs[found] = (x0, x1); found += 1; }
                    }
                    off += Layout::RUN;
                }
                let same = found == opened && (0..found).all(|i| (open[i][0],open[i][2]) == runs[i]);
                if same { for r in &mut open[..opened] { r[3] = y+1; } } else {
                    for r in &open[..opened] { batch.rect(*r)?; }
                    for i in 0..found { open[i] = [runs[i].0, y, runs[i].1, y+1]; }
                    opened = found;
                }
            }
            for r in &open[..opened] { batch.rect(*r)?; }
            batch.send()
        })();
        unsafe { crate::free(texels.cast()); }
        result
    }

    /// Writes back all this buffer has newer, also where only a few rows are
    /// asked for: each time the GPU has to finish first, which takes far
    /// longer than the rows, and games go on to the next ones, strip by strip.
    fn store(&mut self, host: &Host, index: usize) -> Result<(),i32> {
        let (Some(buffers), Some(write)) = (host.buffers, host.write) else { return Ok(()) };
        self.texels.settle(host);
        let s = self.held[index].surface;
        let mine = index as u8+1 | NEWER;
        let (bpp, pitch, base) = (s.bpp(), s.pitch(), s.offset());
        let size = (pitch*s.height).min(VRAM-base);
        // A backend that has no such pixels leaves guest memory as it is.
        let mut block = (base/BLOCK) as usize;
        let end = (base+size).div_ceil(BLOCK) as usize;
        while block < end {
            if self.owner[block] != mine { block += 1; continue }
            let inside = |block: usize| ((block as u32*BLOCK).max(base)-base, ((block as u32+1)*BLOCK).min(base+size)-base);
            let top = inside(block).0/pitch;
            let bottom = (top+STORE_ROWS).min(s.height);
            // Only as many rows as hold something newer.
            let mut last = block;
            for b in block..end {
                if inside(b).1 > bottom*pitch { break }
                if self.owner[b] == mine { last = b; }
            }
            let rows = ((inside(last).1-1)/pitch+1).min(bottom)-top;
            let (mut pixels, mut across) = (core::ptr::null::<u32>(), 0u32);
            let code = (buffers.store)(host.user, &s, top, rows, &mut pixels, &mut across);
            if code < 0 { return Err(code) }
            if pixels.is_null() || across < s.stride { return Err(-25) }
            let written = (inside(block).0, inside(last).1);
            while block <= last {
                if self.owner[block] != mine { block += 1; continue }
                let (from, to) = inside(block);
                let out = write(host.guest, 0x0400_0000 + base + from, to-from);
                if out.is_null() { return Err(-3) }
                let out = unsafe { slice::from_raw_parts_mut(out, (to-from) as usize) };
                let (mut y, mut x) = (from/pitch-top, from%pitch/bpp);
                let mut done = 0;
                while done < out.len() {
                    // The backend's memory may be uncached, where reading
                    // pixel by pixel takes many times as long.
                    let mut row = [0u32;(BLOCK/2) as usize];
                    let count = ((s.stride-x) as usize).min((out.len()-done)/bpp as usize);
                    let row = &mut row[..count];
                    unsafe { copy_out(pixels.add((y*across + x) as usize), row); }
                    let next = done + count*bpp as usize;
                    encode_run(s.format, row, &mut out[done..next]);
                    done = next;
                    (y, x) = (y+1, 0);
                }
                self.owner[block] &= !NEWER;
                block += 1;
            }
            self.note_written(base + written.0, written.1 - written.0);
            // Still this buffer's, but no longer newer.
            self.held[index].known[0] = Known::NONE;
        }
        Ok(())
    }

    /// Whether these bytes can be read in one go and are what a draw samples:
    /// no buffer has newer ones, and the GE's texture cache no older ones.
    pub(crate) fn plain(&self, address: u32, len: u32, host: &Host) -> bool {
        let in_vram = address < 0x0800_0000;
        if in_vram && (address&0x1f_ffff)+len > VRAM || self.layout(address).is_some() || self.newer(address,len) { return false }
        let (from,to) = (TextureCache::place(address),TextureCache::place(address)+len);
        self.texels.lines.iter().zip(&self.texels.cache).all(|(&line,held)| {
            if line == NO_LINE || line >= to || line+128 <= from { return true }
            let (low,high) = (line.max(from),(line+128).min(to));
            let bytes = (host.read)(host.guest,low,high-low);
            !bytes.is_null() && unsafe { slice::from_raw_parts(bytes,(high-low) as usize) }.iter().zip((low-line) as usize..)
                .all(|(&byte,at)| held.valid>>at&1 == 0 || held.bytes[at] == byte)
        })
    }
    /// Makes guest memory hold the newest of these bytes, for something that
    /// reads them there. The address may be in any mirror and run past the
    /// end of video memory.
    pub(crate) fn clean(&mut self, host: &Host, address: u32, bytes: u32) -> Result<(),i32> {
        if let Some(layout) = self.layout(address) {
            // All at once: the runs are out of order, and each would have the
            // same buffer read back again.
            if !self.newer(address, bytes) { return Ok(()) }
            let (low, high) = layout.runs(address, bytes).fold((u32::MAX, 0), |(l,h),(at,size)| (l.min(at), h.max(at+size)));
            return self.clean(host, low, high-low)
        }
        self.each_part(address, bytes, |vram, range| {
            vram.surface_depth(host, range.clone())?;
            let mut block = range.start;
            while block < range.end {
                let owner = vram.owner[block];
                if owner & NEWER != 0 { vram.store(host, (owner & !NEWER) as usize-1)?; }
                // A host that takes no pixels back leaves the block as it is.
                block += 1;
            }
            Ok(())
        })
    }

    /// Gives these bytes to guest memory, for something about to write them
    /// there: what a block holds beside them is written back first.
    pub(crate) fn release(&mut self, host: &Host, address: u32, bytes: u32) -> Result<(),i32> {
        if bytes == 0 { return Ok(()) }
        if let Some(layout) = self.layout(address) {
            for (at, size) in layout.runs(address, bytes) { self.release(host, at, size)?; }
            return Ok(())
        }
        let (first, last) = (address & !(BLOCK-1), (address+bytes-1) & !(BLOCK-1));
        if first != address || first == last && (address+bytes)%BLOCK != 0 { self.clean(host, first, BLOCK)?; }
        if last != first && (address+bytes)%BLOCK != 0 { self.clean(host, last, BLOCK)?; }
        self.each_part(address, bytes, |vram, range| {
            let (mut colours, mut depths) = (0u32, 0u8);
            // Most often there is nothing: a game moves a texture there in
            // hundreds of pieces.
            let any = |held: &[u8]| held.iter().fold(0, |all, held| all | held) != 0;
            if !any(&vram.owner[range.clone()]) && !any(&vram.sunk[range.start*4..range.end*4]) { return Ok(()) }
            for sunk in &mut vram.sunk[range.start*4..range.end*4] {
                if *sunk != 0 { depths |= 1 << ((*sunk & !NEWER) - 1); *sunk = 0; }
            }
            for owner in &mut vram.owner[range] {
                if *owner != 0 { colours |= 1 << ((*owner & !NEWER) - 1); *owner = 0; }
            }
            vram.lose(colours, depths);
            Ok(())
        })
    }

    /// Whether a buffer holds anything newer than guest memory here.
    pub(crate) fn newer(&self, address: u32, bytes: u32) -> bool {
        if address & 0x3f80_0000 != 0x0400_0000 || bytes == 0 { return false }
        if let Some(layout) = self.layout(address) { return layout.runs(address, bytes).any(|(at, size)| self.newer(at, size)) }
        let offset = address & (VRAM-1);
        let bytes = bytes.min(VRAM);
        let drawn = |range: core::ops::Range<usize>| any_newer(&self.owner[range.clone()]) || self.deeper(range);
        drawn(Self::blocks(offset, bytes)) || offset+bytes > VRAM && drawn(Self::blocks(0, offset+bytes-VRAM))
    }

    /// Whether a contiguous byte span at a (possibly mirrored) VRAM address
    /// maps any byte into the physical VRAM range `[target_lo, target_hi)`.
    pub(crate) fn overlaps_physical_with(layout: Option<Layout>, address: u32, bytes: u32, target_lo: u32, target_hi: u32) -> bool {
        if address & 0x3f80_0000 != 0x0400_0000 || bytes == 0 || target_lo >= target_hi { return false }
        if let Some(layout) = layout {
            return layout.runs(address, bytes).any(|(at, size)| {
                let off = at & (VRAM-1);
                off < target_hi && off + size > target_lo
            });
        }
        let offset = address & (VRAM-1);
        let bytes = bytes.min(VRAM);
        let end = offset + bytes;
        if offset < target_hi && end.min(VRAM) > target_lo { return true }
        end > VRAM && end - VRAM > target_lo
    }

    fn each_part(&mut self, address: u32, bytes: u32,
        mut f: impl FnMut(&mut Self, core::ops::Range<usize>) -> Result<(),i32>) -> Result<(),i32> {
        // A read of anything else has nothing to do with video memory.
        if address & 0x3f80_0000 != 0x0400_0000 || bytes == 0 { return Ok(()) }
        if let Some(layout) = self.layout(address) {
            for (at, size) in layout.runs(address, bytes) { f(self, Self::blocks(at & (VRAM-1), size))?; }
            return Ok(())
        }
        let offset = address & (VRAM-1);
        let bytes = bytes.min(VRAM);
        f(self, Self::blocks(offset, bytes))?;
        if offset+bytes > VRAM { f(self, Self::blocks(0, offset+bytes-VRAM))?; }
        Ok(())
    }

    /// The buffer whose pixels are the texture starting here, if one has
    /// them as they are: same format, same rows. Gives the buffer and the
    /// row and column the texture starts at.
    pub(crate) fn sampled(&self, address: u32, stride: u32, format: u32, width: u32, height: u32) -> Option<(usize,u32,u32)> {
        let at = address & (VRAM-1);
        let asked = ([at, stride | format<<16, width, height], self.epoch, self.claims);
        let before = &self.answers[(at>>10 ^ at>>14) as usize & 15];
        let (of, answer) = before.get();
        if of == asked { return answer }
        let mut having = 0;
        let found = self.held.iter().enumerate().filter(|(_,h)| h.live && h.surface.format==format && h.surface.stride==stride)
            .filter_map(|(i,h)| {
                let s = &h.surface;
                let from = at.checked_sub(s.offset())?;
                if from >= s.pitch()*s.height || from%s.bpp() != 0 { return None }
                let (row, column) = (from/s.pitch(), from%s.pitch()/s.bpp());
                let rect = [column, row, (column+width).min(s.stride), (row+height).min(s.height)];
                // One that holds nothing of it any more is only in the way.
                let mine = i as u8+1;
                let known = h.known.iter().any(|known| known.holds(&rect));
                (known || self.spans(s, &rect).any(|r| self.owner[r].iter().any(|o| o & !NEWER == mine))).then_some((i,row,column))
            })
            .inspect(|_| having += 1)
            .max_by_key(|&(i,..)| self.held[i].wanted.wrapping_sub(self.clock.wrapping_add(1)));
        if having < 2 { before.set((asked, found)); }
        found
    }

    /// The runs of blocks a part of a buffer touches, row by row.
    fn spans(&self, s: &Surface, rect: &Rect) -> impl Iterator<Item=core::ops::Range<usize>> {
        let (base, pitch, bpp) = (s.offset(), s.pitch(), s.bpp());
        let (x0, x1) = (rect[0]*bpp, rect[2]*bpp);
        (rect[1]..rect[3]).map(move |y| base+y*pitch).take_while(|&at| at < VRAM)
            .map(move |at| Self::blocks((at+x0).min(VRAM), x1-x0))
    }

    /// Makes a buffer hold the newest pixels of this part of it, before it is
    /// drawn into (`drawn`) or sampled.
    pub(crate) fn claim(&mut self, host: &Host, index: usize, rect: Rect, drawn: bool) -> Result<(),i32> {
        let s = self.held[index].surface;
        let rect = [rect[0].min(s.stride), rect[1].min(s.height), rect[2].min(s.stride), rect[3].min(s.height)];
        if rect[0] >= rect[2] || rect[1] >= rect[3] { return Ok(()) }
        let [into, from] = &self.held[index].known;
        if into.holds(&rect) || !drawn && from.holds(&rect) { return Ok(()) }
        let mine = index as u8+1;
        let mut missing = [0u32;BLOCKS/32];
        let (mut first, mut last) = (usize::MAX, 0);
        let (mut colours, mut depths) = (0u32, 0u8);
        let mut turned: Option<Turned> = None;
        for range in self.spans(&s, &rect) {
            // Nothing to do for a row where nothing changes, and little where
            // only what guest memory has was read back since.
            if self.owner[range.clone()].iter().all(|o| o & !NEWER == mine) {
                if !drawn { continue }
                if self.sunk[range.start*4..range.end*4].iter().all(|&s| s == 0) {
                    self.owner[range].fill(mine | NEWER);
                    continue
                }
            }
            for block in range {
                let owner = self.owner[block];
                if owner & !NEWER != mine {
                    if self.deeper(block..block+1) { self.surface_depth(host, block..block+1)?; }
                    let other = ((owner & !NEWER) as usize).wrapping_sub(1);
                    if owner & NEWER != 0 && self.recastable(host, other, &s, block) {
                        // From one buffer at a time.
                        if turned.as_ref().is_some_and(|t| t.from != other) { if let Some(t) = turned.take() { self.recast(host, index, t)?; } }
                        let t = turned.get_or_insert(Turned { from: other, blocks: [0;BLOCKS/32], first: block, last: block });
                        t.blocks[block/32] |= 1<<(block%32);
                        (t.first, t.last) = (t.first.min(block), t.last.max(block));
                        colours |= 1 << other;
                        // Guest memory never had them.
                        self.owner[block] = mine | NEWER;
                        self.claims = self.claims.wrapping_add(1);
                        if !drawn { continue }
                    } else {
                    if owner & NEWER != 0 { self.store(host, other)?; }
                    if owner != 0 { colours |= 1 << ((owner & !NEWER) - 1); }
                    self.owner[block] = mine;
                    self.claims = self.claims.wrapping_add(1);
                    missing[block/32] |= 1<<(block%32);
                    first = first.min(block);
                    last = last.max(block);
                    }
                }
                if drawn {
                    if self.deeper(block..block+1) { self.surface_depth(host, block..block+1)?; }
                    for sunk in &mut self.sunk[block*4..block*4+4] {
                        if *sunk != 0 { depths |= 1 << ((*sunk & !NEWER) - 1); *sunk = 0; }
                    }
                    self.owner[block] |= NEWER;
                }
            }
        }
        if let Some(t) = turned { self.recast(host, index, t)?; }
        self.lose(colours, depths);
        let (sunk, owners) = (&self.sunk, &self.owner);
        self.held[index].known[!drawn as usize].learn(&rect, (0, rect[2].max(s.width.min(s.stride)), s.height), |y, left, right| {
            let at = s.offset() + y*s.pitch();
            // Past the end of video memory there is nothing to hold.
            if at >= VRAM { return true }
            let row = Self::blocks((at + left*s.bpp()).min(VRAM), (right-left)*s.bpp());
            if drawn { owners[row.clone()].iter().all(|&o| o == mine | NEWER) && sunk[row.start*4..row.end*4].iter().all(|&s| s == 0) }
            else { owners[row].iter().all(|&o| o & !NEWER == mine) }
        });
        if first != usize::MAX && host.buffers.is_some() { self.load(host, &s, &missing, first, last)?; }
        Ok(())
    }

    /// Whether the backend can bring a block of one buffer into another
    /// without guest memory: where both have all of its bytes.
    fn recastable(&self, host: &Host, from: usize, into: &Surface, block: usize) -> bool {
        let at = block as u32*BLOCK;
        host.draw.is_some() && host.buffers.is_some_and(|b| b.recasts != 0)
            && [&self.held[from].surface, into].iter().all(|s| at >= s.offset() && at + BLOCK <= s.offset() + s.pitch()*s.height)
    }
    /// Draws these blocks of one buffer into another that has the same bytes
    /// in a format or a stride of its own.
    fn recast(&mut self, host: &Host, into: usize, mut turned: Turned) -> Result<(),i32> {
        let Some(draw) = host.draw else { return Err(-25) };
        let (s, from) = (&self.held[into].surface, &self.held[turned.from].surface);
        // With what little is left as well: the other one then has nothing to
        // read back once its room is needed.
        let theirs = turned.from as u8+1 | NEWER;
        let (low, high) = (s.offset().max(from.offset()), (s.offset() + s.pitch()*s.height).min(from.offset() + from.pitch()*from.height).min(VRAM));
        let shared = low.div_ceil(BLOCK) as usize..(high/BLOCK) as usize;
        let (owner, sunk) = (&mut self.owner, &self.sunk);
        let left = |owner: &[u8;BLOCKS], b: usize| owner[b] == theirs && sunk[b*4..b*4+4].iter().all(|&s| s == 0);
        let taken: u32 = turned.blocks.iter().map(|b| b.count_ones()).sum();
        let few = taken as usize + 1;
        if shared.clone().filter(|&b| left(owner, b)).take(few).count() < few {
            for block in shared {
                if !left(owner, block) { continue }
                turned.blocks[block/32] |= 1<<(block%32);
                (turned.first, turned.last) = (turned.first.min(block), turned.last.max(block));
                owner[block] = into as u8+1 | NEWER;
            }
        }
        let raster = Raster::recast(s, from);
        let rows = |block: usize| block as u32*BLOCK - s.offset();
        let mut batch = Batch::new(draw, host.user, &raster, |x, y| (x as f32, y as f32));
        Self::parts(s, &turned.blocks, rows(turned.first)/s.pitch(), rows(turned.last+1).div_ceil(s.pitch()), |r| batch.rect(r))?;
        batch.send()
    }
    /// The parts of these rows of a buffer that these blocks are.
    fn parts(s: &Surface, blocks: &[u32;BLOCKS/32], top: u32, bottom: u32, mut rect: impl FnMut(Rect) -> Result<(),i32>) -> Result<(),i32> {
        let (bpp, pitch, base) = (s.bpp(), s.pitch(), s.offset());
        // Runs of blocks, cut into rows, with equal ones below each other
        // joined.
        let mut open: [Rect;16] = [[0;4];16];
        let mut opened = 0;
        for y in top..bottom {
            let mut runs: [(u32,u32);16] = [(0,0);16];
            let mut found = 0;
            let row = base + y*pitch;
            for block in Self::blocks(row, pitch) {
                if blocks[block/32]>>(block%32)&1 == 0 { continue }
                let from = ((block as u32*BLOCK).max(row)-row)/bpp;
                let to = ((block as u32+1)*BLOCK).min(row+pitch).saturating_sub(row)/bpp;
                if found > 0 && (runs[found-1].1 == from || found == runs.len()) { runs[found-1].1 = to; }
                else { runs[found] = (from,to); found += 1; }
            }
            if found == opened && (0..found).all(|i| (open[i][0],open[i][2]) == runs[i]) {
                for r in &mut open[..opened] { r[3] = y+1; }
                continue
            }
            for r in &open[..opened] { rect(*r)?; }
            for i in 0..found { open[i] = [runs[i].0, y, runs[i].1, y+1]; }
            opened = found;
        }
        for r in &open[..opened] { rect(*r)?; }
        Ok(())
    }

    /// Draws guest memory's bytes into these blocks of a buffer.
    fn load(&mut self, host: &Host, s: &Surface, missing: &[u32;BLOCKS/32], first: usize, last: usize) -> Result<(),i32> {
        let (pitch, base) = (s.pitch(), s.offset());
        let size = (pitch*s.height).min(VRAM-base);
        let mut top = ((first as u32*BLOCK).max(base)-base)/pitch;
        let bottom = (((last as u32+1)*BLOCK).min(base+size)-base).div_ceil(pitch);
        while top < bottom {
            let end = bottom.min(top + strip(s.stride));
            if Self::blocks(base+top*pitch, (end-top)*pitch).any(|b| missing[b/32]>>(b%32)&1 != 0) { self.load_rows(host, s, missing, top, end)?; }
            top = end;
        }
        Ok(())
    }
    fn load_rows(&mut self, host: &Host, s: &Surface, missing: &[u32;BLOCKS/32], top: u32, bottom: u32) -> Result<(),i32> {
        let Some(draw) = host.draw else { return Err(-25) };
        let (bpp, pitch, base) = (s.bpp(), s.pitch(), s.offset());
        let rows = bottom-top;
        // Only the columns that are asked for, as wide as GXM takes a texture.
        let (mut left, mut right) = (s.stride, 0);
        Self::parts(s, missing, top, bottom, |r| { (left, right) = (left.min(r[0]), right.max(r[2])); Ok(()) })?;
        left &= !7;
        if left >= right { return Ok(()) }
        let width = (right-left).next_multiple_of(8);
        // They are a texture of their own.
        let count = (width*rows) as usize;
        let texels = unsafe { crate::malloc(count*4).cast::<u32>() };
        if texels.is_null() { return Err(-6) }
        let result = (|| {
            let at = base + top*pitch;
            let bytes = (rows*pitch).min(VRAM-at);
            let guest = (host.read)(host.guest, 0x0400_0000+at, bytes);
            if guest.is_null() { return Err(-3) }
            let guest = unsafe { slice::from_raw_parts(guest, bytes as usize) };
            // Only what is drawn below has to be there.
            unsafe { texels.write_bytes(0, count); }
            let texels = unsafe { slice::from_raw_parts_mut(texels, count) };
            Self::parts(s, missing, top, bottom, |r| {
                for y in r[1]-top..r[3]-top {
                    let (from, to) = (y*pitch + r[0]*bpp, (y*pitch + r[2]*bpp).min(bytes));
                    if from >= to { break }
                    let into = (y*width + r[0]-left) as usize;
                    decode_run(s.format, &guest[from as usize..to as usize], &mut texels[into..into + ((to-from)/bpp) as usize]);
                }
                Ok(())
            })?;
            let raster = Raster::load(s, texels.as_ptr().cast(), width, rows);
            let mut batch = Batch::new(draw, host.user, &raster, |x, y| ((x-left) as f32/width as f32, (y-top) as f32/rows as f32));
            Self::parts(s, missing, top, bottom, |r| batch.rect(r))?;
            batch.send()
        })();
        unsafe { crate::free(texels.cast()); }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ge_create, ge_destroy, ge_start, ge_run_buffers, ge_sync};

    /// A backend that draws untextured and loaded rectangles one pixel at a
    /// time, which is all these lists hold.
    struct Screen { ram: Vec<u8>, vram: Vec<u8>, held: Vec<(Surface, Vec<u32>)>, room: usize, stores: usize, recasts: usize, turns: u32, loaded: std::collections::HashMap<u32,u32>, out: Vec<u32>, depth: std::collections::HashMap<u32,Vec<u32>>,
        /// The depth buffers with a surface behind them, and how many fit.
        deep: Vec<u32>, deep_room: usize }
    impl Screen {
        fn new() -> Self { Self { ram: vec![0;65536], vram: vec![0;VRAM as usize], held: vec![], room: 99, stores: 0, recasts: 0, turns: 0, loaded: Default::default(), out: vec![], depth: Default::default(), deep: vec![], deep_room: 99 } }
        fn at(&mut self, s: &Surface) -> &mut (Surface, Vec<u32>) { self.held.iter_mut().find(|h| h.0.same(s)).unwrap() }
        fn user(&mut self) -> *mut c_void { (self as *mut Self).cast() }
        fn half(&self, at: usize) -> u16 { u16::from_le_bytes([self.vram[at], self.vram[at+1]]) }
        fn word(&self, at: usize) -> u32 { u32::from_le_bytes(self.vram[at..at+4].try_into().unwrap()) }
    }
    extern "C" fn read(p: *mut c_void, at: u32, n: u32) -> *const u8 { write(p, at, n) }
    extern "C" fn write(p: *mut c_void, at: u32, n: u32) -> *mut u8 {
        let s = unsafe { &mut *p.cast::<Screen>() };
        let (memory, base) = if at >= 0x0800_0000 { (&mut s.ram, 0x0800_0000) } else { (&mut s.vram, 0x0400_0000) };
        memory.get_mut((at-base) as usize..(at-base+n) as usize).map_or(core::ptr::null_mut(), |b| b.as_mut_ptr())
    }
    extern "C" fn reserve(p: *mut c_void, want: *const Surface) -> i32 {
        let (s, want) = unsafe { (&mut *p.cast::<Screen>(), *want) };
        if !s.held.iter().any(|h| h.0.same(&want)) {
            if s.held.len() >= s.room { return 1 }
            // What a new surface holds is no one's: it must never be seen.
            s.held.push((want, vec![0xdead_beef; (want.stride*want.height) as usize]));
        }
        if want.depth != Surface::NO_DEPTH && !s.deep.contains(&want.depth) {
            if s.deep.len() >= s.deep_room { return 1 }
            s.deep.push(want.depth);
        }
        0
    }
    extern "C" fn store(p: *mut c_void, from: *const Surface, row: u32, rows: u32, pixels: *mut *const u32, pitch: *mut u32) -> i32 {
        let (s, from) = unsafe { (&mut *p.cast::<Screen>(), *from) };
        assert!(rows > 0 && rows <= STORE_ROWS);
        s.stores += 1;
        let first = (row*from.stride) as usize;
        s.out = s.at(&from).1[first..first+(rows*from.stride) as usize].to_vec();
        unsafe { *pixels = s.out.as_ptr(); *pitch = from.stride; }
        0
    }
    extern "C" fn forget(p: *mut c_void, what: *const Surface) {
        let (s, what) = unsafe { (&mut *p.cast::<Screen>(), *what) };
        s.held.retain(|h| !h.0.same(&what));
    }
    extern "C" fn draw(p: *mut c_void, v: *const Vertex, n: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
        let (s, v, r) = unsafe { (&mut *p.cast::<Screen>(), slice::from_raw_parts(v, n as usize), &*r) };
        assert!(r.depth_test == 0 && r.depth_write == 0 || s.deep.contains(&r.target.depth), "depth without a surface: {:x}", r.target.depth);
        if r.shader == 4 {
            let depth = s.depth.entry(r.target.depth).or_insert_with(|| vec![0; 1024*512]);
            for q in v.chunks_exact(6) {
                let (a, b) = (q[0], q[4]);
                for y in a.y as u32..b.y as u32 { for x in a.x as u32..b.x as u32 {
                    let across = |from: f32, to: f32, at: u32, p: f32, q: f32| from + (to-from)*(at as f32 + 0.5 - p)/(q-p);
                    let (u, w) = (across(a.u,b.u,x,a.x,b.x), across(a.v,b.v,y,a.y,b.y));
                    let (tx, ty) = ((u*r.texture_width as f32) as u32, (w*r.texture_height as f32) as u32);
                    let z = unsafe { r.texture.cast::<u32>().add((ty*r.texture_width+tx) as usize).read() } & 0xffff;
                    depth[(y*1024+x) as usize] = z;
                } }
            }
            return 0
        }
        if r.shader == 5 {
            let (from, held) = s.at(&r.source).clone();
            let bytes: Vec<u8> = held.iter().flat_map(|&p| encode(from.format, p).to_le_bytes().into_iter().take(from.bpp() as usize)).collect();
            s.recasts += 1;
            let (to, pixels) = s.at(&r.target);
            for q in v.chunks_exact(6) {
                for y in q[0].y as u32..q[4].y as u32 { for x in q[0].x as u32..q[4].x as u32 {
                    let at = (to.offset() + y*to.pitch() + x*to.bpp() - from.offset()) as usize;
                    let stored = bytes[at..at+to.bpp() as usize].iter().rev().fold(0, |v, &b| v<<8 | u32::from(b));
                    pixels[(y*to.stride+x) as usize] = decode(to.format, stored);
                } }
            }
            return 0
        }
        let source = (r.source.address != 0).then(|| s.at(&r.source).1.clone());
        // (Of memory's own bytes, all four channels are new.)
        if source.is_none() && !r.texture.is_null() && r.frame_read != 0 && r.write == [1.0; 4] {
            *s.loaded.entry(r.target.address).or_default() += v.chunks_exact(6).map(|q| ((q[4].x-q[0].x)*(q[4].y-q[0].y)) as u32).sum::<u32>();
        }
        let depth_pass = |existing: u32, incoming: u32| match r.depth_func {
            0 => false,
            1 => true,
            2 => incoming == existing,
            3 => incoming != existing,
            4 => incoming < existing,
            5 => incoming <= existing,
            6 => incoming > existing,
            7 => incoming >= existing,
            _ => true,
        };
        if r.color_write != 0 {
            let mut depth = (r.depth_test != 0 || r.depth_write != 0).then(|| s.depth.entry(r.target.depth).or_insert_with(|| vec![0; 1024*512]).clone());
            let pixels = &mut s.at(&r.target).1;
            for q in v.chunks_exact(6) {
                let (a, b) = (q[0], q[4]);
                let z = (q[0].z*65536.0) as u32;
                for y in a.y as u32..b.y as u32 { for x in a.x as u32..b.x as u32 {
                    if r.depth_test != 0 {
                        let existing = depth.as_ref().unwrap()[(y*1024+x) as usize];
                        if !depth_pass(existing, z) { continue }
                    }
                    if r.depth_write != 0 {
                        if let Some(d) = depth.as_mut() { d[(y*1024+x) as usize] = z; }
                    }
                    let across = |from: f32, to: f32, at: u32, p: f32, q: f32| from + (to-from)*(at as f32 + 0.5 - p)/(q-p);
                    let (u, w) = (across(a.u,b.u,x,a.x,b.x), across(a.v,b.v,y,a.y,b.y));
                    let (tx, ty) = ((u*r.texture_width as f32) as u32, (w*r.texture_height as f32) as u32);
                    pixels[(y*r.target.stride+x) as usize] = if let Some(source) = &source {
                        source[((ty+r.source_row)*r.source.stride + tx + r.source_column) as usize]
                    } else if r.texture.is_null() { b.rgba } else {
                        unsafe { r.texture.cast::<u32>().add((ty*r.texture_width+tx) as usize).read() }
                    };
                } }
            }
            if let Some(d) = depth { s.depth.insert(r.target.depth, d); }
        } else if r.depth_write != 0 {
            let depth = s.depth.entry(r.target.depth).or_insert_with(|| vec![0; 1024*512]);
            for q in v.chunks_exact(6) {
                let z = (q[0].z*65536.0) as u32;
                for y in q[0].y as u32..q[4].y as u32 { for x in q[0].x as u32..q[4].x as u32 {
                    if r.depth_test != 0 && !depth_pass(depth[(y*1024+x) as usize], z) { continue }
                    depth[(y*1024+x) as usize] = z;
                } }
            }
        }
        0
    }
    extern "C" fn depth(p: *mut c_void, of: *const Surface, rows: u32, values: *mut *const u32, pitch: *mut u32) -> i32 {
        let (s, of) = unsafe { (&mut *p.cast::<Screen>(), &*of) };
        s.stores += 1;
        let Some(held) = s.depth.get(&of.depth) else { return 0 };
        unsafe { *values = held.as_ptr(); *pitch = 1024; }
        rows as i32
    }
    extern "C" fn forget_depth(p: *mut c_void, of: *const Surface) -> i32 {
        let s = unsafe { &mut *p.cast::<Screen>() };
        let Some(i) = (match unsafe { of.as_ref() } { Some(of) => s.deep.iter().position(|&d| d == of.depth), None => (!s.deep.is_empty()).then_some(0) }) else { return 0 };
        // The next surface there starts with other values.
        s.depth.insert(s.deep.remove(i), vec![0; 1024*512]);
        1
    }
    const CALLS: Buffers = Buffers { reserve, store, forget, depth: Some(depth), texture: None, aside: None, forget_depth: Some(forget_depth), recasts: 0, mesh_held: None, mesh_keep: None };

    struct List { words: Vec<u32>, data: Vec<u32> }
    impl List {
        fn new() -> Self { Self { words: vec![0x10080000, 0xd4000000, 0xd5000000|271<<10|479, 0x16000000|271<<10|479, 0xd3000000], data: vec![] } }
        fn buffer(&mut self, at: u32, stride: u32, format: u32) -> &mut Self {
            self.words.extend([0x9c000000|at, 0x9d000000|stride, 0xd2000000|format]); self
        }
        fn rect(&mut self, r: [u32;4], color: u32) -> &mut Self {
            let at = 0x8000 + self.data.len() as u32*4;
            self.data.extend([color, r[0]|r[1]<<16, 0, color, r[2]|r[3]<<16, 0]);
            self.words.extend([0x1e000000, 0x1280011c, 0x01000000|at, 0x04060002]); self
        }
        /// A through-mode sprite that shows a texture texel for pixel.
        fn texture(&mut self, r: [u32;4], at: u32, stride: u32, format: u32, size: u32) -> &mut Self {
            let data = 0x8000 + self.data.len() as u32*4;
            self.data.extend([0, !0, r[0]|r[1]<<16, 0, (r[2]-r[0])|(r[3]-r[1])<<16, !0, r[2]|r[3]<<16, 0]);
            self.words.extend([0x1e000001, 0x1280011e, 0x01000000|data, 0xcb000000, 0xa0000000|at&0xffffff, 0xa8000000|(at>>24)<<16|stride,
                0xb8000000|size, 0xc3000000|format, 0xc2000000, 0xc6000000, 0xc7000101, 0xc9000103, 0x04060002]); self
        }
        /// Rectangles from here on test and write this depth buffer, or none.
        fn depth(&mut self, at: Option<u32>) -> &mut Self {
            match at {
                Some(at) => self.words.extend([0x9e000000|at, 0x9f000000|512, 0x23000001, 0xde000001, 0xe7000000]),
                None => self.words.push(0x23000000),
            }
            self
        }
        fn run(&mut self, screen: &mut Screen, ge: *mut crate::Ge) {
            self.words.extend([0x0f000000, 0x0c000000]);
            assert!(self.words.len()*4 < 0x8000);
            for (i, w) in self.words.iter().enumerate() { screen.ram[i*4..i*4+4].copy_from_slice(&w.to_le_bytes()); }
            for (i, w) in self.data.iter().enumerate() { screen.ram[0x8000+i*4..0x8004+i*4].copy_from_slice(&w.to_le_bytes()); }
            unsafe {
                assert_eq!(ge_start(ge, 0x0800_0000), 0);
                let code = ge_run_buffers(ge, 0, 1<<20, Some(read), Some(write), &Buffers { recasts: screen.turns, ..CALLS }, Some(draw), screen.user());
                assert_eq!((code, crate::ge_fault(ge)), (0, 0));
            }
        }
    }
    /// Runs a list and leaves what it drew in video memory.
    fn show(list: &mut List, screen: &mut Screen) {
        let ge = ge_create();
        list.run(screen, ge);
        unsafe { assert_eq!(ge_sync(ge, 0x0400_0000, VRAM, 0, Some(read), Some(write), &CALLS, screen.user()), 0); ge_destroy(ge); }
    }

    #[test]
    fn what_was_written_is_known_by_its_place() {
        let mut vram = Box::new(Vram::new());
        let then = vram.written();
        vram.note_written(0x1_0000, 0x1_0000);
        assert!(vram.written_since(0x0401_0000, 1, then) && vram.written_since(0x0400_fff0, 17, then));
        assert!(!vram.written_since(0x0400_0000, 0x1_0000, then) && !vram.written_since(0x0402_0000, 0x1000, then));
        // In every mirror, and once around the end.
        assert!(vram.written_since(0x0461_0000, 16, then) && vram.written_since(0x041f_fff0, 0x1_0020, then));
        let then = vram.written();
        assert!(!vram.written_since(0x0401_0000, 1, then));
        vram.note_written(VRAM - 16, 32);
        assert!(vram.written_since(0x0400_0000, 4, then) && vram.written_since(0x041f_0000, 4, then) && !vram.written_since(0x0401_0000, 4, then));
        let then = vram.written();
        vram.note_written(0x12345, 3*VRAM);
        assert!((0..VRAM/Vram::PIECE).all(|piece| vram.written_since(0x0400_0000 + piece*Vram::PIECE, 1, then)));
    }
    /// The steps of a glow lie beside and below one another in the same rows,
    /// each a buffer with an address of its own.
    #[test]
    fn windows_of_a_buffer_are_drawn_into_it() {
        let mut screen = Screen::new();
        let ge = ge_create();
        let mut stores = [0; 3];
        for stores in &mut stores {
            List::new().buffer(0x161800, 1024, 0).rect([0,0,64,64], !0)
                .buffer(0x161880, 1024, 0).texture([0,0,64,64], 0x0416_1800, 1024, 0, 0x606)
                .buffer(0x181800, 1024, 0).texture([0,0,64,64], 0x0416_1880, 1024, 0, 0x606)
                .buffer(0x161800, 1024, 0).rect([0,0,64,64], 0xff00_00ff).run(&mut screen, ge);
            *stores = screen.stores;
        }
        // Only as it grew.
        assert_eq!((screen.held.len(), stores), (1, [stores[0]; 3]));
        unsafe { assert_eq!(ge_sync(ge, 0x0400_0000, VRAM, 0, Some(read), Some(write), &CALLS, screen.user()), 0); ge_destroy(ge); }
        assert_eq!([0x161800, 0x161880, 0x1618fe, 0x161900, 0x181800, 0x181880].map(|at| screen.half(at)), [0x1f, !0, !0, 0, !0, 0]);
    }

    /// Whatever is drawn into and out of windows, and past the ends of their
    /// rows, memory ends up as if there were only memory.
    #[test]
    fn windows_leave_memory_as_the_ge_does() { random_copies(0); }
    #[test]
    fn a_buffer_taken_over_in_another_format_has_the_same_bytes() { assert!(random_copies(1) > 1000); }
    /// Lists that draw between buffers all over each other, against a model
    /// that keeps every byte. Gives how often one took over from another.
    fn random_copies(turns: u32) -> usize {
        let (mut seed, mut recasts) = (1u32, 0);
        let mut below = |n: u32| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; (seed >> 4) % n };
        for case in 0..300 {
            let (mut screen, mut list) = (Screen::new(), List::new());
            if case % 3 == 2 { screen.room = 2; }
            screen.turns = turns;
            let mut memory = vec![0u8; VRAM as usize];
            let ge = ge_create();
            for _ in 0..1+below(3) {
                for _ in 0..1+below(12) {
                    let (stride, format) = [(1024, 0), (512, 3), (512, 0), (512, 1), (1024, 2)][below(5) as usize];
                    let bpp = if format == 3 { 4 } else { 2 };
                    let mut place = || 0x20000 + below(3)*0x20000 + below(3)*stride*bpp + below(8)*128;
                    let (to, mut from) = (place(), place());
                    let (x, y) = (below(3)*32, below(3)*32);
                    // Not what it draws over itself.
                    if from + 65*stride*bpp > to + y*stride*bpp && from < to + (y+65)*stride*bpp { from = 0x100000 + from%0x20000; }
                    let r = [x, y, x+64, y+64];
                    let at = |start: u32, x: u32, y: u32| (start + (y*stride + x)*bpp) as usize;
                    let texels: Option<Vec<u32>> = (below(3) != 0).then(|| (0..64*64).map(|i| {
                        let at = at(from, i%64, i/64);
                        decode(format, memory[at..at+bpp as usize].iter().rev().fold(0, |all, &b| all<<8 | u32::from(b)))
                    }).collect());
                    let color = [0u32, 0xff, 0xff00, 0xff_00ff, 0xff_ffff][below(5) as usize] | 0xff00_0000;
                    for i in 0..64*64 {
                        let at = at(to, x+i%64, y+i/64);
                        let stored = encode(format, texels.as_ref().map_or(color, |t| t[i as usize]));
                        memory[at..at+bpp as usize].copy_from_slice(&stored.to_le_bytes()[..bpp as usize]);
                    }
                    list.buffer(to, stride, format);
                    if texels.is_some() { list.texture(r, 0x0400_0000 | from, stride, format, 0x606); } else { list.rect(r, color); }
                }
                core::mem::replace(&mut list, List::new()).run(&mut screen, ge);
            }
            unsafe { assert_eq!(ge_sync(ge, 0x0400_0000, VRAM, 0, Some(read), Some(write), &CALLS, screen.user()), 0); ge_destroy(ge); }
            let wrong = screen.vram.iter().zip(&memory).position(|(a, b)| a != b);
            assert_eq!(wrong, None, "case {case}");
            recasts += screen.recasts;
        }
        recasts
    }

    /// God of War draws a blur into a buffer of its own. With depth behind
    /// that one too there was no room, and the screen's depth went missing.
    #[test]
    fn a_buffer_drawn_without_depth_gets_none() {
        let (mut screen, ge) = (Screen::new(), ge_create());
        screen.deep_room = 1;
        let mut list = List::new();
        list.buffer(0, 512, 3).depth(Some(0x118000)).rect([0,0,64,64], 0xff0000ff)
            .buffer(0x1ec000, 512, 3).depth(None).rect([0,0,64,32], 0xff00ff00)
            .buffer(0, 512, 3).rect([0,0,32,32], 0xffff0000).depth(Some(0x118000)).rect([32,32,64,64], 0xffffffff);
        list.run(&mut screen, ge);
        assert_eq!(screen.deep, [0x0411_8000]);
        assert_eq!(screen.at(&Surface { address: 0x041e_c000, stride: 512, format: 3, ..Surface::NONE }).0.depth, Surface::NO_DEPTH);
        unsafe { ge_destroy(ge); }
    }

    #[test]
    fn depth_that_made_room_for_another_is_asked_for_again() {
        let (mut screen, ge) = (Screen::new(), ge_create());
        screen.deep_room = 1;
        let mut list = List::new();
        // Drawn again in the first: its depth is gone by then.
        list.buffer(0, 512, 3).depth(Some(0x118000)).rect([0,0,64,64], 0xff0000ff)
            .buffer(0x88000, 512, 3).depth(Some(0x160000)).rect([0,0,64,32], 0xff00ff00)
            .buffer(0, 512, 3).depth(Some(0x118000)).rect([0,0,32,32], 0xffff0000)
            .buffer(0x88000, 512, 3).depth(Some(0x160000)).rect([0,0,64,32], 0xff00ff00);
        list.run(&mut screen, ge);
        unsafe { ge_destroy(ge); }
    }

    /// Depth given up for want of room is still there for the next frame, as
    /// games test against what the frame before left.
    #[test]
    fn depth_given_up_for_room_keeps_its_values() {
        let (mut screen, ge) = (Screen::new(), ge_create());
        screen.deep_room = 1;
        let mut list = List::new();
        list.words.extend([0x9e020000, 0x9f000200, 0xd6000000, 0xd700ffff]);
        list.buffer(0, 512, 3).words.push(0xd3000401);
        list.rect([0,0,480,16], 0);
        let at = list.data.len();
        (list.data[at-4], list.data[at-1]) = (0x5678, 0x5678);
        list.words.push(0xd3000000);
        list.run(&mut screen, ge);
        // Another buffer with a depth of its own, for which there is no room.
        let mut list = List::new();
        list.buffer(0x88000, 512, 3).depth(Some(0x160000)).rect([0,0,64,32], 0xff00ff00);
        list.run(&mut screen, ge);
        assert_eq!(screen.deep, [0x0416_0000]);
        // Back in the first.
        let mut list = List::new();
        list.buffer(0, 512, 3).depth(Some(0x20000)).words.extend([0xde000007, 0xe7000001]);
        list.rect([0,0,480,16], 0xff0000ff);
        list.run(&mut screen, ge);
        let kept = screen.depth.iter().find(|(d,_)| **d & 0x1fffff == 0x20000).unwrap().1;
        assert_eq!((kept[0], kept[1024*15+479]), (0x5678, 0x5678));
        unsafe { ge_destroy(ge); }
    }
    fn show_screen(ge: *mut crate::Ge, screen: &mut Screen, address: u32) -> i32 {
        unsafe { crate::ge_show(ge, address, 512, 3, Some(read), Some(write), &CALLS, Some(draw), screen.user()) }
    }

    /// A screen copied from the buffer it was drawn in, and one that had to
    /// make room, are in the backend's buffer when a display asks.
    #[test]
    fn the_buffer_shown_holds_the_newest_pixels() {
        let (mut screen, ge) = (Screen::new(), ge_create());
        let mut list = List::new();
        list.buffer(0x88000, 512, 3).rect([0,0,64,64], 0xff0000ff).buffer(0x110000, 512, 3).rect([0,0,64,64], 0xff00ff00);
        // 64 by 64 pixels from the second buffer to the first.
        list.words.extend([0xb2110000, 0xb3040200, 0xb4088000, 0xb5040200, 0xeb000000, 0xec000000, 0xee000000|63<<10|63, 0xea000001]);
        list.run(&mut screen, ge);
        let shown = Surface { address: 0x0408_8000, stride: 512, format: 3, ..Surface::NONE };
        assert_eq!(screen.at(&shown).1[0], 0xff0000ff, "the transfer went to memory");
        assert_eq!(show_screen(ge, &mut screen, 0x4408_8000), 0);
        let pixels = &screen.at(&shown).1;
        assert_eq!((pixels[0], pixels[63*512+63], pixels[64]), (0xff00ff00, 0xff00ff00, 0));

        // The buffer made room for another.
        screen.room = 2;
        List::new().buffer(0, 512, 3).rect([0,0,8,8], !0).buffer(0x110000, 512, 3).rect([0,0,8,8], !0).run(&mut screen, ge);
        assert!(!screen.held.iter().any(|h| h.0.same(&shown)));
        assert_eq!(show_screen(ge, &mut screen, 0x0408_8000), 0);
        assert_eq!(screen.at(&shown).1[0], 0xff00ff00);

        assert_eq!(show_screen(ge, &mut screen, 0x0880_0000), -1, "not video memory");
        unsafe { ge_destroy(ge); }
    }

    #[test]
    fn a_state_put_aside_comes_back() {
        let (mut screen, ge) = (Screen::new(), ge_create());
        List::new().buffer(0x88000, 512, 3).run(&mut screen, ge);
        unsafe { assert_eq!(crate::ge_save_state(ge, 3), 0); }
        // A system dialog's list, which leaves its own registers.
        List::new().buffer(0x110000, 256, 1).run(&mut screen, ge);
        unsafe {
            assert_eq!((crate::ge_restore_state(ge, 3), crate::ge_restore_state(ge, 4), crate::ge_save_state(ge, 4)), (0, -1, -1));
        }
        List::new().rect([0,0,8,8], 0xff123456).run(&mut screen, ge);
        assert_eq!(screen.at(&Surface { address: 0x0408_8000, stride: 512, format: 3, ..Surface::NONE }).1[0], 0xff123456);
        unsafe { ge_destroy(ge); }
    }

    #[test]
    fn a_buffer_starts_with_what_memory_holds_and_goes_back_to_it() {
        let mut screen = Screen::new();
        for (i, b) in screen.vram.iter_mut().enumerate() { *b = (i*7 + i/512) as u8; }
        let before = screen.vram.clone();
        // An odd place in each format: what is beside the rectangle stays.
        show(List::new().buffer(0x10010, 512, 0).rect([3,1,20,5], 0xff00ff00)
            .buffer(0x80000, 64, 1).rect([1,0,3,2], 0xff0000ff).buffer(0xc0000, 512, 3).rect([100,3,101,4], 0x80112233), &mut screen);
        for i in (0..VRAM as usize).step_by(2) {
            let inside = |base: usize, pitch: usize, bytes: usize, r: [usize;4]| i >= base && {
                let (x, y) = ((i-base)%pitch/bytes, (i-base)/pitch);
                (r[0]..r[2]).contains(&x) && (r[1]..r[3]).contains(&y)
            };
            let want = if inside(0x10010,1024,2,[3,1,20,5]) { 0x07e0 } else if inside(0x80000,128,2,[1,0,3,2]) { 0x801f }
                else if inside(0xc0000,2048,4,[100,3,101,4]) { if i%4==0 {0x2233} else {0x8011} }
                else { u16::from_le_bytes([before[i], before[i+1]]) };
            assert_eq!(screen.half(i), want, "at {i:x}");
        }
    }
    #[test]
    fn a_buffer_read_in_another_format_gives_the_bytes_the_ge_stored() {
        let mut screen = Screen::new();
        show(List::new().buffer(0x10000, 512, 3).rect([0,0,64,64], 0x8010_f808)
            // As 565 pixels, twice as many to a row.
            .buffer(0x100000, 512, 3).texture([0,0,64,64], 0x0401_0000, 1024, 0, 0x606), &mut screen);
        // 0xf808 is red 8, green 0, blue 31 and 0x8010 red 16, green 0, blue 16.
        assert_eq!((screen.word(0x100000), screen.word(0x100004)), (0xffff_0042, 0xff84_0084));
    }
    /// A texture that declares more of a buffer than is sampled takes only what
    /// is sampled from memory, and the rest once a draw comes to it.
    #[test]
    fn only_what_is_sampled_comes_from_memory() {
        let (mut screen, ge) = (Screen::new(), ge_create());
        for (i, b) in screen.vram.iter_mut().enumerate() { *b = (i*7 + i/512) as u8; }
        let before = screen.vram.clone();
        let memory = |x: usize, y: usize| { let at = 0x20000 + (y*512+x)*4; u32::from_le_bytes(before[at..at+4].try_into().unwrap()) };
        List::new().buffer(0x20000, 512, 3).rect([0,0,8,8], 0xff123456)
            .buffer(0x100000, 512, 3).texture([0,0,40,20], 0x0402_0000, 512, 3, 0x808).run(&mut screen, ge);
        let first = screen.loaded[&0x0402_0000];
        assert!((40*20-64..=96*24).contains(&first), "{first}");
        List::new().buffer(0x100000, 512, 3).texture([0,0,200,100], 0x0402_0000, 512, 3, 0x808).run(&mut screen, ge);
        assert!((200*100-64..=256*112).contains(&screen.loaded[&0x0402_0000]));
        unsafe { assert_eq!(ge_sync(ge, 0x0410_0000, 512*4*100, 0, Some(read), Some(write), &CALLS, screen.user()), 0); }
        for y in 0..100 { for x in 0..200 {
            let want = if x < 8 && y < 8 { 0x123456 } else { memory(x, y) & 0xffffff };
            assert_eq!(screen.word(0x100000 + (y*512+x)*4) & 0xffffff, want, "{x} {y}");
        } }
        unsafe { ge_destroy(ge); }
    }
    /// A buffer used on as another format, or read as one, strip by strip,
    /// goes back to memory once and not for each strip.
    #[test]
    fn strips_of_a_drawn_buffer_are_written_back_together() {
        for read in [false, true] {
            let mut screen = Screen::new();
            let ge = ge_create();
            let mut list = List::new();
            list.buffer(0x20000, 512, 3).rect([0,0,480,128], 0xff123456);
            if read { list.buffer(0x100000, 512, 3); } else { list.buffer(0x20000, 1024, 0); }
            for y in (0..128).step_by(16) {
                if read { list.texture([0,y,64,y+16], 0x0402_0000 + y*2048, 1024, 0, 0x40a); }
                else { list.rect([0,y,64,y+16], 0xff0000ff); }
            }
            list.run(&mut screen, ge);
            assert_eq!(screen.stores, 1, "read {read}");
            unsafe { ge_destroy(ge); }
        }
    }
    /// Whose a texture is, is not looked for again until it may have changed.
    #[test]
    fn a_texture_is_a_buffers_as_soon_as_one_has_drawn_it() {
        let (mut screen, mut vram) = (Screen::new(), Vram::new());
        let host = Host { read, write: Some(write), draw: Some(draw), buffers: Some(CALLS), user: screen.user(), guest: screen.user() };
        let look = |vram: &Vram| [0, 1].map(|_| vram.sampled(0x0402_0000, 512, 3, 64, 64));
        assert_eq!(look(&vram), [None; 2]);
        let want = Surface { address: 0x0402_0000, stride: 512, format: 3, width: 480, height: 272, ..Surface::NONE };
        let index = vram.target(&host, &want, false).unwrap();
        assert_eq!(look(&vram), [None; 2]);
        // Below it, and then in it.
        vram.claim(&host, index, [0, 128, 64, 144], true).unwrap();
        assert_eq!(look(&vram), [None; 2]);
        vram.claim(&host, index, [0, 0, 64, 16], true).unwrap();
        assert_eq!(look(&vram), [Some((index, 0, 0)); 2]);
        vram.release(&host, 0x0402_0000, 0x4_0000).unwrap();
        assert_eq!(look(&vram), [None; 2]);
        vram.claim(&host, index, [0, 0, 64, 16], true).unwrap();
        assert_eq!(look(&vram), [Some((index, 0, 0)); 2]);
    }
    /// What the GE's texture cache read before a buffer drawn over it went back
    /// to memory, it still gives until the list flushes it: also where the
    /// backend had the texture and nothing read those bytes.
    #[test]
    fn a_kept_texture_stays_in_the_cache_when_a_buffer_is_written_over_it() {
        extern "C" fn kept(_: *mut c_void, _: u32) -> i32 { 1 }
        extern "C" fn first_texel(p: *mut c_void, _: *const Vertex, _: u32, _: *const u16, _: u32, r: *const Raster) -> i32 {
            let (s, r) = unsafe { (&mut *p.cast::<Screen>(), &*r) };
            if r.target.address == 0x0410_0000 { s.ram[0xfffc..].copy_from_slice(&unsafe { r.texture.cast::<u32>().read() }.to_le_bytes()); }
            else { s.at(&r.target).1.fill(0xff33_3333); }
            0
        }
        let calls = Buffers { texture: Some(kept), ..CALLS };
        let (mut screen, ge) = (Screen::new(), ge_create());
        screen.vram[0x20000..0x21000].fill(0x11);
        let mut run = |list: &mut List| {
            list.words.extend([0x0f000000, 0x0c000000]);
            for (i, w) in list.words.iter().enumerate() { screen.ram[i*4..i*4+4].copy_from_slice(&w.to_le_bytes()); }
            for (i, w) in list.data.iter().enumerate() { screen.ram[0x8000+i*4..0x8004+i*4].copy_from_slice(&w.to_le_bytes()); }
            unsafe {
                assert_eq!(ge_start(ge, 0x0800_0000), 0);
                assert_eq!(ge_run_buffers(ge, 0, 1<<20, Some(read), Some(write), &calls, Some(first_texel), screen.user()), 0);
            }
            (screen.stores, u32::from_le_bytes(screen.ram[0xfffc..].try_into().unwrap()))
        };
        run(List::new().buffer(0x100000, 512, 3).texture([0,0,16,16], 0x0402_0000, 16, 3, 0x404));
        for flush in [false, true] {
            let mut list = List::new();
            list.buffer(0x100000, 512, 3).texture([0,0,16,16], 0x0402_0000, 16, 3, 0x404)
                .buffer(0x20000, 512, 3).rect([0,0,480,32], 0xff33_3333)
                // Written back for a palette in it.
                .words.extend([0xb0020000, 0xb1040000, 0xc4000001]);
            list.buffer(0x100000, 512, 3).texture([0,0,16,16], 0x0402_0000, 32, 0, 0x404);
            if !flush { let last = list.words.iter().rposition(|&w| w == 0xcb000000).unwrap(); list.words.remove(last); }
            let (stores, texel) = run(&mut list);
            assert_eq!((stores, texel), if flush { (2, 0xff31_659c) } else { (1, 0xff10_208c) }, "flush {flush} {texel:x}");
        }
        unsafe { ge_destroy(ge); }
    }
    #[test]
    fn what_is_drawn_from_a_texture_over_its_own_buffer_is_kept() {
        let mut screen = Screen::new();
        // The texture's rows reach past the ones drawn, so fetching it writes
        // back the very blocks the draw goes to. Two strips to a block.
        show(List::new().buffer(0x10000, 512, 3).rect([0,0,64,32], 0x8010_f808)
            .texture([0,32,16,64], 0x0401_0000, 1024, 0, 0x909)
            .texture([16,32,32,64], 0x0401_0000, 1024, 0, 0x909), &mut screen);
        for x in [0, 16] { assert_eq!((screen.word(0x20000+x*4), screen.word(0x20004+x*4)), (0xffff_0042, 0xff84_0084), "strip at {x}"); }
    }
    /// The layouts recorded on a PSP (edramswizzle.expected, and its checks of
    /// the second mirror under every translation).
    #[test]
    fn the_mirrors_show_the_layouts_a_psp_has() {
        for (translation, flipped) in [(0,0x600), (0x200,0x1040), (0x400,0x2040), (0x800,0x4040), (0x1000,0x8040)] {
            let layout = Layout::new(translation, false);
            for at in (0..VRAM).step_by(4) { assert_eq!(layout.stored(at), at^flipped); }
            // Either mirror shows every byte once.
            let wide = Layout::new(translation, true);
            let mut seen = vec![false; (VRAM/4) as usize];
            for at in (0..VRAM).step_by(4) { assert!(!core::mem::replace(&mut seen[(wide.stored(at)/4) as usize], true)); }
        }
        let wide = Layout::new(0, true);
        assert_eq!([0x000,0x200,0x400,0x600].map(|at| wide.stored(at)), [0x600,0x200,0x400,0x000]);
        assert_eq!((wide.stored(0x3171e), Layout::new(0x400,false).stored(0x88000)), (0x3111e, 0x8a040));
    }
    #[test]
    fn a_texture_in_a_mirror_is_read_in_its_layout() {
        for (mirror, wide) in [(0x20_0000u32, false), (0x60_0000, true)] {
            let mut screen = Screen::new();
            let layout = Layout::new(0x400, wide);
            for at in (0..0x8000u32).step_by(4) {
                let to = layout.stored(0x10000+at) as usize;
                screen.vram[to..to+4].copy_from_slice(&(0xff00_0000|at).to_le_bytes());
            }
            show(List::new().buffer(0x100000, 512, 3).texture([0,0,64,32], 0x0401_0000+mirror, 256, 3, 0x806), &mut screen);
            for (x, y) in [(0,0), (8,0), (63,0), (17,5), (63,31)] {
                assert_eq!(screen.word(0x100000 + (y*512+x)*4), 0xff00_0000 | ((y*256+x)*4) as u32, "{mirror:x} at {x},{y}");
            }
        }
    }
    /// What a list drew reaches a read through a mirror, and a transfer into
    /// one lands where the mirror shows it.
    #[test]
    fn drawn_pixels_and_transfers_go_through_the_mirrors() {
        let mut screen = Screen::new();
        let layout = Layout::new(0x400, true);
        let mut list = List::new();
        list.buffer(0x10000, 256, 3).rect([0,0,256,16], 0xff112233).rect([8,0,16,1], 0xff445566);
        // Eight pixels, one run, from the plain address into the fourth mirror.
        list.words.extend([0xb2010020, 0xb3040100, 0xb4630000, 0xb5040100, 0xeb000000, 0xec000000, 0xee000007, 0xea000001]);
        show(&mut list, &mut screen);
        assert_eq!(screen.word(layout.stored(0x30000) as usize), 0xff445566);
        assert_eq!(screen.word(0x30000), 0);
    }
    /// Depth is stored where a PSP has it, through either layout, and read
    /// back in order through the mirror for it. Only a read moves it.
    #[test]
    fn drawn_depth_reaches_memory_when_it_is_read() {
        for (format, mirror) in [(1u32, 0x20_0000u32), (3, 0x60_0000)] {
            let mut screen = Screen::new();
            let ge = ge_create();
            let mut list = List::new();
            list.words.extend([0x9e020000, 0x9f000200, 0xd6000000, 0xd700ffff]);
            list.buffer(0x80000, 512, format);
            // A clear that writes depth alone, in two bands.
            for (y, z) in [(0, 0x1234), (16, 0x4321)] {
                list.words.push(0xd3000401);
                list.rect([0,y,480,y+16], 0);
                let at = list.data.len();
                (list.data[at-4], list.data[at-1]) = (z, z);
                list.words.push(0xd3000000);
            }
            list.run(&mut screen, ge);
            assert_eq!(screen.stores, 0);
            let layout = Layout::new(0x400, format == 3);
            let mut sampled = List::new();
            sampled.buffer(0x100000, 512, 2).texture([0,0,64,32], 0x0402_0000 + mirror, 512, 2, 0x909);
            sampled.run(&mut screen, ge);
            // Once for the depth, once for the buffer it lies before.
            assert_eq!(screen.stores, 2);
            assert_eq!([0,64,1024*16].map(|at| screen.half(layout.stored(0x20000+at) as usize)), [0x1234,0x1234,0x4321]);
            // Beside what was drawn, memory stays as it was.
            assert_eq!(screen.half(layout.stored(0x20000+1024*32) as usize), 0);
            unsafe { ge_sync(ge, 0x0410_0000, 0x10000, 0, Some(read), Some(write), &CALLS, screen.user()); ge_destroy(ge); }
            assert_eq!([0x100000, 0x100000+1024*16].map(|at| screen.half(at)), [0x1234,0x4321]);
        }
    }
    /// Depth drawn over a buffer's pixels has them written back once, not
    /// once for every block: each time is a wait for the GPU.
    #[test]
    fn depth_over_a_buffer_writes_it_back_once() {
        let mut screen = Screen::new();
        let ge = ge_create();
        let mut list = List::new();
        list.buffer(0x20000, 512, 3).rect([0,0,480,200], 0xff123456);
        list.words.extend([0x9e020000, 0x9f000200, 0xd6000000, 0xd700ffff]);
        list.buffer(0x100000, 512, 3).words.push(0xd3000401);
        list.rect([0,0,480,64], 0);
        list.words.push(0xd3000000);
        list.run(&mut screen, ge);
        assert_eq!(screen.stores, 1);
        unsafe { ge_destroy(ge); }
    }
    /// A mesh that samples the buffer it draws into, and memory past it,
    /// reads it once however many batches it is drawn in; the next one reads
    /// what it drew.
    #[test]
    fn a_primitive_samples_memory_as_it_was() {
        let mut screen = Screen::new();
        let ge = ge_create();
        let mut list = List::new();
        list.buffer(0x10000, 256, 3).rect([0,0,256,272], 0xff0000ff);
        for _ in 0..2 {
            list.texture([0,0,1,1], 0x0401_0000, 256, 3, 0x908);
            list.words.pop();
            let at = list.data.len()-8;
            list.data.truncate(at);
            for i in 0..200u32 { list.data.extend([250<<16, !0, i, 0, 1 | 300<<16, !0, (i+1) | 1<<16, 0]); }
            list.words.push(0x0406_0000 | 400);
        }
        list.run(&mut screen, ge);
        assert_eq!(screen.stores, 2);
        unsafe { ge_destroy(ge); }
    }
    /// A buffer drawn over a depth buffer starts with its values, as on a PSP.
    #[test]
    fn a_buffer_over_drawn_depth_shows_it() {
        let mut screen = Screen::new();
        let mut list = List::new();
        list.words.extend([0x9e020000, 0x9f000200, 0xd6000000, 0xd700ffff]);
        list.buffer(0x80000, 512, 3).words.push(0xd3000401);
        list.rect([0,0,480,16], 0);
        let at = list.data.len();
        (list.data[at-4], list.data[at-1]) = (0x5678, 0x5678);
        list.words.push(0xd3000000);
        // All of the same memory, as 16-bit pixels, with one drawn over.
        list.buffer(0x20000, 512, 2).rect([0,0,1,1], 0xffffffff);
        show(&mut list, &mut screen);
        let layout = Layout::new(0x400, true);
        assert_eq!(screen.half(0x20000), 0xffff);
        assert_eq!(screen.half(layout.stored(0x20000+512) as usize), 0x5678);
    }
    #[test]
    fn a_texture_goes_on_into_the_buffer_below() {
        let mut screen = Screen::new();
        // Two buffers of 272 rows, the second right after the first, and a
        // texture of 512 rows over both of them.
        show(List::new().buffer(0x10000, 256, 3).rect([0,0,256,272], 0xff0000ff)
            .buffer(0x54000, 256, 3).rect([0,0,256,240], 0xff00ff00)
            .buffer(0x100000, 512, 3).texture([0,0,16,272], 0x0401_0000, 256, 3, 0x908)
            .texture([16,0,32,272], 0x0403_0000, 256, 3, 0x908), &mut screen);
        let at = |x: usize, y: usize| screen.word(0x100000 + (y*512+x)*4);
        assert_eq!((at(0,0), at(0,271)), (0xff00_00ff, 0xff00_00ff));
        // Starting at row 128, the first buffer ends 144 rows down.
        assert_eq!((at(16,0), at(16,143), at(16,144), at(16,271)), (0xff00_00ff, 0xff00_00ff, 0xff00_ff00, 0xff00_ff00));
    }
    #[test]
    fn a_buffer_read_as_it_is_never_goes_through_memory() {
        let mut screen = Screen::new();
        let ge = ge_create();
        List::new().buffer(0x10000, 512, 1).rect([0,0,256,64], 0xff0000ff).buffer(0x100000, 512, 3)
            .texture([0,0,64,64], 0x0401_0000 + 2*32, 512, 1, 0x606).run(&mut screen, ge);
        assert_eq!(screen.stores, 0);
        unsafe { ge_sync(ge, 0x0410_0000, 4, 0, Some(read), Some(write), &CALLS, screen.user()); ge_destroy(ge); }
        assert_eq!(screen.word(0x100000), 0xff00_00ff);
    }
    #[test]
    fn overlapping_buffers_share_their_bytes() {
        let mut screen = Screen::new();
        show(List::new().buffer(0x10000, 512, 3).rect([0,0,480,8], 0xff112233)
            // The same memory as 4444, over the second row, then the first again.
            .buffer(0x10800, 512, 2).rect([0,0,2,1], 0xf0f0f0f0)
            .buffer(0x10000, 512, 3).rect([2,1,3,2], 0xffffffff), &mut screen);
        assert_eq!([0x10000,0x10800,0x10804,0x10808,0x1080c].map(|at| screen.word(at)),
            [0xff112233,0xffff_ffff,0xff112233,0xffff_ffff,0xff112233]);
    }
    #[test]
    fn the_cpu_and_transfers_see_what_was_drawn_and_are_seen() {
        let mut screen = Screen::new();
        let ge = ge_create();
        List::new().buffer(0x10000, 512, 3).rect([0,0,480,8], 0xff112233).run(&mut screen, ge);
        // The CPU writes one pixel of it.
        unsafe { assert_eq!(ge_sync(ge, 0x0401_0004, 4, 1, Some(read), Some(write), &CALLS, screen.user()), 0); }
        screen.vram[0x10004..0x10008].copy_from_slice(&[9,9,9,9]);
        let mut list = List::new();
        // A transfer takes four pixels of the buffer to its second row.
        list.words.extend([0xb2010000, 0xb3040200, 0xb4010800, 0xb5040200, 0xeb000000, 0xec000000, 0xee000003, 0xea000001]);
        list.buffer(0x10000, 512, 3).rect([3,0,4,1], 0xffffffff).run(&mut screen, ge);
        unsafe { ge_sync(ge, 0x0400_0000, VRAM, 0, Some(read), Some(write), &CALLS, screen.user()); ge_destroy(ge); }
        assert_eq!([0,4,8,12,16].map(|at| screen.word(0x10000+at)), [0xff112233,0x09090909,0xff112233,0xffffffff,0xff112233]);
        assert_eq!([0,4,8,12,16].map(|at| screen.word(0x10800+at)), [0xff112233,0x09090909,0xff112233,0xff112233,0xff112233]);
    }
    #[test]
    fn any_number_of_buffers_keep_their_pixels() {
        for room in [1, 3, 99] {
            let mut screen = Screen::new();
            screen.room = room;
            let mut list = List::new();
            for round in 0..2 { for i in 0..40 {
                list.buffer(i*0x8000, 64, 3).rect([round,0,round+1,1], 0xff000000 | (i+1)<<(8*round));
            } }
            show(&mut list, &mut screen);
            for i in 0..40u32 {
                let at = (i*0x8000) as usize;
                assert_eq!((screen.word(at), screen.word(at+4)), (0xff000000|(i+1), 0xff000000|(i+1)<<8), "room {room} buffer {i}");
            }
        }
    }

    #[test]
    fn depth_written_by_cpu_is_loaded_for_depth_test() {
        let mut screen = Screen::new();
        let layout = Layout::new(0x400, false);
        for x in 0..32u32 {
            let z: u16 = if x & 1 == 0 { 0x9a96 } else { 0x0070 };
            let to = layout.stored(0x20000 + x * 2) as usize;
            screen.vram[to..to+2].copy_from_slice(&z.to_le_bytes());
        }
        let mut list = List::new();
        list.buffer(0x10000, 512, 0).rect([0, 0, 32, 1], 0xff0000ff);
        list.words.extend([0x9e020000, 0x9f000200, 0x23000001, 0xde000007, 0xe7000001]);
        list.rect([0, 0, 32, 1], 0xff00ff00);
        let at = list.data.len();
        (list.data[at-4], list.data[at-1]) = (16000, 16000);
        show(&mut list, &mut screen);
        for x in 0..32usize {
            let want = if x & 1 == 0 { 0x001f } else { 0x07e0 };
            assert_eq!(screen.half(0x10000 + x * 2), want, "x={x}");
        }
    }

    #[test]
    fn colour_drawn_into_depth_memory_is_loaded_and_reloaded() {
        for format in [0u32, 3] {
            let mut screen = Screen::new();
            let ge = ge_create();
            let layout = Layout::new(0x400, format == 3);
            let c32 = |v: u16| decode(0, v as u32);
            let mut list = List::new();
            list.buffer(0x10000, 512, format).rect([0, 0, 32, 32], 0xff0000ff);
            // Fill depth rows 0 and 16 via colour draws into the stored layout addresses.
            for (row, z) in [(0u32, 0x8000u16), (16u32, 0x1000u16)] {
                for x in (0..32u32).step_by(16) {
                    list.buffer(layout.stored(0x80000 + row * 1024 + x * 2), 16, 0).rect([0, 0, 16, 1], c32(z));
                }
            }
            list.buffer(0x10000, 512, format);
            list.words.extend([0x9e080000, 0x9f000200, 0x23000001, 0xde000006, 0xe7000001]);
            list.rect([0, 0, 32, 1], 0xff00ff00);
            let at = list.data.len(); (list.data[at-4], list.data[at-1]) = (16000, 16000);
            list.rect([0, 16, 32, 17], 0xff00ff00);
            let at = list.data.len(); (list.data[at-4], list.data[at-1]) = (16000, 16000);
            list.run(&mut screen, ge);
            unsafe { assert_eq!(ge_sync(ge, 0x0401_0000, 0x10000, 0, Some(read), Some(write), &CALLS, screen.user()), 0); }
            let bpp = if format == 3 { 4 } else { 2 };
            let read_px = |s: &Screen, row: usize| if format == 3 { s.word(0x10000 + row * 512 * bpp) & 0xffffff } else { s.half(0x10000 + row * 512 * bpp) as u32 };
            let (blue, green) = if format == 3 { (0x0000ff, 0x00ff00) } else { (0x001f, 0x07e0) };
            assert_eq!(read_px(&screen, 0), blue, "format={format} row 0 should be protected initially");
            assert_eq!(read_px(&screen, 16), green, "format={format} row 16 should pass initially");

            // Overwrite row 0's depth memory via colour draw to 0x1000 and re-test row 0.
            let mut list2 = List::new();
            list2.words.push(0x23000000);
            for x in (0..32u32).step_by(16) {
                list2.buffer(layout.stored(0x80000 + x * 2), 16, 0).rect([0, 0, 16, 1], c32(0x1000));
            }
            list2.buffer(0x10000, 512, format);
            list2.words.extend([0x9e080000, 0x9f000200, 0x23000001, 0xde000006, 0xe7000001]);
            list2.rect([0, 0, 32, 1], 0xff00ff00);
            let at = list2.data.len(); (list2.data[at-4], list2.data[at-1]) = (16000, 16000);
            list2.run(&mut screen, ge);
            unsafe { assert_eq!(ge_sync(ge, 0x0400_0000, VRAM, 0, Some(read), Some(write), &CALLS, screen.user()), 0); ge_destroy(ge); }
            assert_eq!(read_px(&screen, 0), green, "format={format} row 0 should pass after reload");
            assert_eq!(read_px(&screen, 16), green, "format={format} row 16 should stay green");
        }
    }
}
