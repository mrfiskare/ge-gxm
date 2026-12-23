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
}

pub(crate) enum Walked { Stalled, Finished, Paused, Budget, BadAddress(u32), Failed }

/// Commands are read a block at a time.
struct Window { words: [u32;16], start: u32, count: u32 }
impl Window {
    /// The words read already from this one on, at most `most`.
    fn rest(&self, pc: u32, most: u32) -> &[u32] {
        let from = pc.wrapping_sub(self.start)/4;
        &self.words[from as usize..(from + most.min(self.count - from)) as usize]
    }
    fn word(&mut self, mem: &mut impl PspMemory, pc: u32) -> Option<u32> {
        if pc.wrapping_sub(self.start) >= self.count*4 {
            let words = 16 - (pc/4)%16;
            self.start = pc;
            self.count = words;
            if mem.read_words(pc, &mut self.words[..words as usize]).is_none() {
                // The end of memory may come sooner than the block's.
                self.count = 1;
                if mem.read_words(pc, &mut self.words[..1]).is_none() { self.count = 0; return None }
            }
            crate::prof::count(crate::prof::Count::Words, self.count);
            crate::prof::read(crate::prof::Count::List, pc, unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast(), 4*self.count as usize) });
        }
        Some(self.words[(pc.wrapping_sub(self.start)/4) as usize])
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

/// Whether a list may go on there.
fn valid(address: u32) -> bool {
    matches!(address, 0x0400_0000..=0x047f_ffff | 0x0800_0000..=0x0bff_ffff | 0x0001_0000..=0x0001_3fff)
}

/// The commands that do nothing at all when their register has the value
/// already. A matrix's number says where its next one goes each time, and one
/// that is not supported is refused.
static NOTHING_NEW: [bool;256] = {
    let mut nothing = ONLY_A_REGISTER;
    let mut i = 0;
    while i < 256 {
        if matches!(i, 0x2a..=0x2b | 0x3a..=0x41 | 0xf0..=0xf9) || !crate::supported(i as u8, 0) { nothing[i] = false; }
        i += 1;
    }
    nothing
};

impl List {
    pub(crate) const EMPTY: Self = Self::new(0);
    pub(crate) const fn new(pc: u32) -> Self {
        Self { pc, offset: 0, stack: [Return { address:0, offset:0, base:None };32], depth: 0, pause: false }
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
    pub(crate) fn walk(&mut self, ge: &mut GeState, mem: &mut impl PspMemory, visitor: &mut Visitor, stall: u32, budget: u32) -> Walked {
        ge.offset = self.offset;
        let result = self.run(ge, mem, visitor, physical(stall), budget);
        let result = if visitor.draw_waiting(ge, mem) != 0 { Walked::Failed } else { result };
        self.offset = ge.offset;
        result
    }

    fn run(&mut self, ge: &mut GeState, mem: &mut impl PspMemory, visitor: &mut Visitor, stall: u32, budget: u32) -> Walked {
        let mut window = Window { words: [0;16], start: 0, count: 0 };
        let mut left = budget;
        while left != 0 {
            let mut pc = self.pc;
            if stall != 0 && pc == stall { return Walked::Stalled }
            let Some(word) = window.word(mem, pc) else { return Walked::BadAddress(pc) };
            let mut command = Command(word);
            let most = if stall > pc { ((stall - pc)/4).min(left) } else { left };
            let words = window.rest(pc, most);
            // Most of a list's words set a register, and many of them do
            // nothing at all.
            let mut other = None;
            for (i, &word) in words.iter().enumerate() {
                command = Command(word);
                let opcode = command.opcode();
                match opcode {
                    op::NOP | 0xff => continue,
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
                    // Games set the same state again before every draw.
                    if NOTHING_NEW[opcode as usize] && ge.register(opcode) == command.data() {
                        if matches!(opcode, 0xa0..=0xc9) { visitor.texture_dirty = true; }
                        continue
                    }
                    if !matches!(opcode, 0x2b | 0x3b | 0x3d | 0x3f | 0x41) {
                        self.pc = pc.wrapping_add(4*i as u32);
                        if visitor.holds_up(command, ge) && visitor.draw_waiting(ge, mem) != 0 { return Walked::Failed }
                        ge.set_plain_register(command);
                        if !visitor.register(command) { return Walked::Failed }
                        continue
                    }
                }
                other = Some(i);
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
                self.pc = pc.wrapping_add(4*ge.upload_matrix_run(&words[at..]) as u32);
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
                op::RET => if let Some(back) = self.pop(ge) { next = back; },
                op::END => {
                    let before = window.word(mem, pc.wrapping_sub(4)).map_or(Command(0), Command);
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
                                0x12 => if let Some(back) = self.pop(ge) { next = back; },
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
                op::TRANSFER_START => window.count = 0,
                _ => (),
            }
            self.pc = next;
            if let Some(end) = end { return end }
        }
        Walked::Budget
    }
}
