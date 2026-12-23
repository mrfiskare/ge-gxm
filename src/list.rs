// SPDX-License-Identifier: GPL-3.0-or-later
//! Walks a display list the way the GE does: jumps, calls, returns, signals,
//! and jumps that depend on whether a bounding box is on the screen
//! (PPSSPP GPU/GPUCommon.cpp, Copyright 2012- PPSSPP Project,
//! GPL-2.0-or-later).
use nativeres_core::{command::{op, Command}, ge_state::GeState, memory::{physical, PspMemory}};
use crate::Visitor;

const BOUNDING_BOX: u8 = 0x07;
const BOUNDING_BOX_JUMP: u8 = 0x09;
const SIGNAL: u8 = 0x0e;

#[derive(Clone,Copy)]
struct Return { address: u32, offset: u32, base: Option<u32> }

pub(crate) struct List {
    pc: u32,
    /// The offset address is the list's own, zero when it starts.
    offset: u32,
    stack: [Return;32],
    depth: usize,
    /// A signal asked for a pause at the next FINISH.
    pause: bool,
    /// `Walk::same` is what the registers hold: a list's own runs change them,
    /// and between lists anything may.
    known: bool,
}

pub(crate) enum Walked { Stalled, Finished, Paused, Budget, BadAddress(u32), Failed }

/// Commands are read a block at a time.
struct Window { words: [u32;PAGE as usize], start: u32, count: u32 }
/// Two blocks: a list that calls another is still there when that returns.
struct Windows { two: [Window;2], now: usize }
/// The words of a kilobyte, which is what a host that keeps memory in pieces
/// has of it at least.
const PAGE: u32 = 256;
impl Window {
    #[inline(always)]
    fn has(&self, pc: u32) -> bool { pc.wrapping_sub(self.start) < self.count*4 }
}
impl Windows {
    fn forget(&mut self) { for window in &mut self.two { window.count = 0; } }
    /// The words read already from this one on, at most `most`.
    fn rest(&self, pc: u32, most: u32) -> &[u32] {
        let window = &self.two[self.now];
        let from = pc.wrapping_sub(window.start)/4;
        &window.words[from as usize..(from + most.min(window.count - from)) as usize]
    }
    /// The word there; `ahead` is how many follow until the list stalls, or 0.
    #[inline(always)]
    fn word(&mut self, mem: &mut impl PspMemory, pc: u32, ahead: u32) -> Option<u32> {
        if !self.two[self.now].has(pc) { self.read(mem, pc, ahead)? }
        let window = &self.two[self.now];
        Some(window.words[(pc.wrapping_sub(window.start)/4) as usize])
    }
    /// Four times as many words where the list just goes on: a list that is
    /// called has a few, one that calls no others has thousands. All of them
    /// where it stalls soon: many games hand a list over in small pieces.
    #[inline(never)]
    fn read(&mut self, mem: &mut impl PspMemory, pc: u32, ahead: u32) -> Option<()> {
        let window = &self.two[self.now];
        let on = window.count != 0 && pc == window.start.wrapping_add(window.count*4);
        let block = if !on { 16 } else if window.count <= 16 { 64 } else { PAGE };
        if !on {
            self.now ^= 1;
            if self.two[self.now].has(pc) { return Some(()) }
        }
        let window = &mut self.two[self.now];
        let short = 16 - (pc/4)%16;
        let long = if (1..=PAGE).contains(&ahead) { ahead.min(PAGE - (pc/4)%PAGE) } else { block - (pc/4)%block };
        window.start = pc;
        // The end of memory may come sooner than the block's.
        window.count = [long, short, 1].into_iter().find(|&n| mem.read_words(pc, &mut window.words[..n as usize]).is_some()).unwrap_or(0);
        if window.count == 0 { return None }
        crate::prof::count(crate::prof::Count::Words, window.count);
        crate::prof::read(crate::prof::Count::List, pc, unsafe { core::slice::from_raw_parts(window.words.as_ptr().cast(), 4*window.count as usize) });
        Some(())
    }
}

/// The commands neither the list nor `Visitor::command` does anything for.
static ONLY_A_REGISTER: [bool;256] = {
    let mut only = [true;256];
    let others = [op::JUMP, BOUNDING_BOX_JUMP, op::CALL, op::RET, op::END, op::FINISH, SIGNAL, op::ORIGIN, op::OFFSET_ADDRESS,
        op::VERTEX_ADDRESS, op::INDEX_ADDRESS, op::PRIM, BOUNDING_BOX, op::BEZIER, op::SPLINE, op::TRANSFER_START, 0xc4, 0xcb, 0xf7];
    let mut i = 0;
    while i < others.len() { only[others[i] as usize] = false; i += 1; }
    only
};

/// The BASE command that is in force.
fn base(ge: &GeState) -> Command { Command(u32::from(op::BASE) << 24 | ge.register(op::BASE)) }

/// Whether a list may go on there.
fn valid(address: u32) -> bool {
    matches!(address, 0x0400_0000..=0x047f_ffff | 0x0800_0000..=0x0bff_ffff | 0x0001_0000..=0x0001_3fff)
}

/// The commands that do nothing at all when their register has the value
/// already. A matrix's number says where its next one goes each time, and one
/// that is not supported is refused.
static NOTHING_NEW: [bool;256] = {
    let mut nothing = [false;256];
    let mut i = 0;
    while i < 256 {
        nothing[i] = ONLY_A_REGISTER[i] && !matches!(i, 0x2a..=0x2b | 0x3a..=0x41 | 0xf0..=0xf9) && crate::supported(i as u8, 0);
        i += 1;
    }
    nothing
};
/// For each opcode the word that would do nothing now, or one of another
/// opcode if there is none. Games set the same state again before every draw,
/// and leave room in their lists that is zero.
struct Same([u32;256]);
impl Same {
    fn become_of(&mut self, registers: &[u32;256]) {
        /// A word's opcode, or another where none does nothing, and what the
        /// register adds.
        static PARTS: [[u32;256];2] = {
            let mut parts = [[0;256];2];
            let mut i = 0;
            while i < 256 {
                (parts[0][i], parts[1][i]) = if NOTHING_NEW[i] { ((i as u32) << 24, !0) } else { (!((i as u32) << 24), 0) };
                i += 1;
            }
            parts
        };
        for (((same, register), opcode), mask) in self.0.iter_mut().zip(registers).zip(&PARTS[0]).zip(&PARTS[1]) { *same = opcode | register & mask; }
        self.0[op::NOP as usize] = 0;
    }
    #[inline(always)]
    fn set(&mut self, command: Command) {
        let opcode = command.opcode() as usize;
        if opcode != op::NOP as usize && NOTHING_NEW[opcode] { self.0[opcode] = command.0; }
    }
    /// How many of these words, from the first on, do nothing.
    #[inline(always)]
    fn nothing(&self, words: &[u32]) -> usize {
        let new = |word: u32| word ^ self.0[(word >> 24) as usize];
        let (fours, _) = words.as_chunks::<4>();
        let n = 4*fours.iter().take_while(|w| new(w[0]) | new(w[1]) | new(w[2]) | new(w[3]) == 0).count();
        n + words[n..].iter().take(4).take_while(|&&word| new(word) == 0).count()
    }
}

/// What walking a list needs beside it, kept from one run to the next.
pub(crate) struct Walk { same: Same, window: Windows }
impl Walk {
    pub(crate) const NEW: Self = Self { same: Same([0;256]),
        window: Windows { two: [const { Window { words: [0;PAGE as usize], start: 0, count: 0 } };2], now: 0 } };
}

impl List {
    pub(crate) const EMPTY: Self = Self::new(0);
    pub(crate) const fn new(pc: u32) -> Self {
        Self { pc, offset: 0, stack: [Return { address:0, offset:0, base:None };32], depth: 0, pause: false, known: false }
    }

    /// How deep plain calls are: the GE has room for two, and a signal's
    /// call starts the count again.
    fn calls(&self) -> usize {
        self.stack[..self.depth].iter().rev().take_while(|r| r.base.is_none()).count()
    }
    fn push(&mut self, back: Return) -> bool {
        let Some(slot) = self.stack.get_mut(self.depth) else { return false };
        *slot = back;
        self.depth += 1;
        true
    }
    fn pop(&mut self, ge: &mut GeState) -> Option<u32> {
        self.depth = self.depth.checked_sub(1)?;
        let back = self.stack[self.depth];
        ge.offset = back.offset;
        if let Some(base) = back.base { ge.set_register(Command((op::BASE as u32) << 24 | base)); }
        Some(physical(back.address))
    }

    /// Runs the list until it stalls (`stall` zero for never), ends, fails or
    /// has run `budget` commands.
    pub(crate) fn walk(&mut self, walk: &mut Walk, ge: &mut GeState, mem: &mut impl PspMemory, visitor: &mut Visitor, stall: u32, budget: u32) -> Walked {
        ge.offset = self.offset;
        let result = self.run(walk, ge, mem, visitor, physical(stall), budget);
        let result = if visitor.draw_waiting(ge, mem) != 0 { Walked::Failed } else { result };
        self.offset = ge.offset;
        result
    }

    fn run(&mut self, Walk { same, window }: &mut Walk, ge: &mut GeState, mem: &mut impl PspMemory, visitor: &mut Visitor, stall: u32, budget: u32) -> Walked {
        // Whoever gave the list more may have written it anew.
        window.forget();
        if !self.known { same.become_of(ge.registers()); self.known = true; }
        let mut left = budget;
        while left != 0 {
            let mut pc = self.pc;
            if stall != 0 && pc == stall { return Walked::Stalled }
            let ahead = if stall > pc { (stall - pc)/4 } else { 0 };
            let Some(word) = window.word(mem, pc, ahead) else { return Walked::BadAddress(pc) };
            let mut command = Command(word);
            let most = if ahead != 0 { ahead.min(left) } else { left };
            let words = window.rest(pc, most);
            // Most of a list's words set a register, and many of them do
            // nothing at all.
            let mut other = None;
            let mut i = 0;
            loop {
                i += same.nothing(&words[i..]);
                let Some(&word) = words.get(i) else { break };
                i += 1;
                command = Command(word);
                let opcode = command.opcode();
                match opcode {
                    op::NOP => continue,
                    // Some games fill the room they leave with these.
                    0xff => { same.0[0xff] = word; continue }
                    // Where the next vertices lie, and more of the same mesh.
                    op::VERTEX_ADDRESS | op::INDEX_ADDRESS => {
                        ge.apply_address(command);
                        ge.set_plain_register(command);
                        continue
                    }
                    op::PRIM if visitor.joins(command, ge) => {
                        ge.set_plain_register(command);
                        ge.advance_after_draw(command.data() & 0xffff);
                        continue
                    }
                    _ => (),
                }
                if ONLY_A_REGISTER[opcode as usize] {
                    if !matches!(opcode, 0x2b | 0x3b | 0x3d | 0x3f | 0x41) {
                        self.pc = pc.wrapping_add(4*(i as u32 - 1));
                        if visitor.holds_up(command, ge) && visitor.draw_waiting(ge, mem) != 0 { return Walked::Failed }
                        ge.set_plain_register(command);
                        same.set(command);
                        if !visitor.register(command) { return Walked::Failed }
                        continue
                    }
                }
                other = Some(i - 1);
                break
            }
            let Some(at) = other else {
                self.pc = pc.wrapping_add(4*words.len() as u32);
                left -= words.len() as u32;
                continue
            };
            left -= at as u32 + 1;
            pc = pc.wrapping_add(4*at as u32);
            self.pc = pc;
            let data = command.data();
            let mut next = pc.wrapping_add(4);
            if visitor.holds_up(command, ge) && visitor.draw_waiting(ge, mem) != 0 { return Walked::Failed }
            if ONLY_A_REGISTER[command.opcode() as usize] {
                // A matrix's numbers.
                let run = ge.upload_matrix_run(&words[at..]) as u32;
                self.pc = pc.wrapping_add(4*run);
                left -= run - 1;
                continue
            }
            let mut end = None;
            match command.opcode() {
                op::JUMP => {
                    let target = ge.relative_address(data & !3);
                    if !valid(target) { return Walked::BadAddress(target) }
                    next = target;
                }
                BOUNDING_BOX_JUMP if !visitor.on_screen => {
                    let target = ge.relative_address(data & !3);
                    if !valid(target) { return Walked::BadAddress(target) }
                    next = target;
                }
                // A call to nowhere, or a third one deep, is passed over.
                op::CALL => {
                    let target = ge.relative_address(data & !3);
                    if valid(target) && self.calls() < 2
                        && self.push(Return { address: next, offset: ge.offset, base: None }) { next = target; }
                }
                op::RET => if let Some(back) = self.pop(ge) { next = back; same.set(base(ge)); },
                op::END => {
                    let before = window.word(mem, pc.wrapping_sub(4), 0).map_or(Command(0), Command);
                    match before.opcode() {
                        op::FINISH if self.pause => { self.pause = false; end = Some(Walked::Paused); }
                        op::FINISH => end = Some(Walked::Finished),
                        SIGNAL => {
                            let to = ((before.data() & 0xffff) << 16 | data & 0xffff) & !3;
                            let kind = before.data() >> 16;
                            let target = match kind {
                                0x10 | 0x11 => physical(to),
                                0x13 | 0x14 => physical(to.wrapping_add(pc.wrapping_sub(4))),
                                _ => ge.relative_address(to),
                            };
                            match kind {
                                0x03 => self.pause = true,
                                0x10 | 0x13 | 0x15 => {
                                    if !valid(target) { return Walked::BadAddress(target) }
                                    next = target;
                                }
                                0x11 | 0x14 | 0x16 => {
                                    if !valid(target) { return Walked::BadAddress(target) }
                                    let base = Some(ge.register(op::BASE));
                                    if self.push(Return { address: next, offset: ge.offset, base }) { next = target; }
                                }
                                0x12 => if let Some(back) = self.pop(ge) { next = back; same.set(base(ge)); },
                                // Handlers and barriers are for whoever runs the lists.
                                _ => (),
                            }
                        }
                        _ => (),
                    }
                }
                op::ORIGIN => ge.offset = pc,
                op::OFFSET_ADDRESS | op::VERTEX_ADDRESS | op::INDEX_ADDRESS => ge.apply_address(command),
                _ => (),
            }
            ge.set_register(command);
            visitor.command(command, ge, mem);
            if visitor.error != 0 { return Walked::Failed }
            match command.opcode() {
                op::PRIM | BOUNDING_BOX => ge.advance_after_draw(data & 0xffff),
                op::BEZIER | op::SPLINE => ge.advance_after_draw(nativeres_core::patch::Surface::point_count(data)),
                // The list itself may have been written.
                op::TRANSFER_START => window.forget(),
                _ => (),
            }
            self.pc = next;
            if let Some(end) = end { return end }
        }
        Walked::Budget
    }
}
