//! Where the front end's time goes, and how much of what it reads is what it
//! read before: only with the feature "profile". Time is exclusive: a section
//! that begins stops the clock of the one around it.
// SPDX-License-Identifier: GPL-3.0-or-later
#![allow(dead_code)]

/// The order is that of `GE_PROFILE_*` in ge.h.
#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum Section { Outside, Walk, Join, Gather, Copy, Judge, Triangles, State, Describe, Texture, Memory, Vertices, Backend, Counting,
    /// Room for a copy of a buffer that is drawn from itself.
    Aside }
pub(crate) const SECTIONS: usize = 15;
#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum Count {
    Switches, Words, Prims, Meshes, MeshTriangles, Pieces, CpuDraws, CpuVertices, Backend,
    /// Bytes read, then those of them that the frame before, or this one, had
    /// at the same address, and that either had anywhere.
    Vertices, VerticesSame, VerticesFound, VerticesNow,
    Indices, IndicesSame, IndicesFound, IndicesNow,
    List, ListSame, ListFound, ListNow,
    /// Meshes whose registers are those of an earlier one.
    States, StatesFound, StatesNow,
    /// Meshes drawn with a state prepared before.
    Prepared,
    /// Kept textures looked through for changes, and their bytes.
    Looked, LookedBytes,
}
pub(crate) const COUNTS: usize = 27;
/// Kinds of draws on the CPU that are told apart; the last takes the rest.
#[cfg(feature = "profile")]
pub(crate) const KINDS: usize = 16;

/// First mesh admission failure, in order within each gate. Mixed means
/// that a single CPU call batches parts with different failures.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
#[repr(u8)]
pub(crate) enum Fallback {
    Unclassified, MeshesOff, TooFew, Clear, Format, Morph, Flat, RowSpill,
    FrameFeedback, NonfiniteFog, NonfiniteTransform, NoPacking,
    Unpacked, NumericBounds, ClipW, NearPlane, FarPlane, SideClipPlane,
    Screen, Tall, Depth, Mixed, Count,
}

#[cfg(not(feature = "profile"))]
mod with {
    use super::*;
    pub(crate) struct Within;
    #[inline(always)] pub(crate) fn section(_: Section) -> Within { Within }
    #[inline(always)] pub(crate) fn count(_: Count, _: u32) {}
    pub(crate) struct Kind;
    #[inline(always)] pub(crate) fn kind(_: impl FnOnce() -> u32, _: u32) -> Kind { Kind }
    #[inline(always)] pub(crate) fn fallback(_: impl FnOnce() -> Fallback) -> Kind { Kind }
}

#[cfg(feature = "profile")]
mod with {
    use super::*;
    use crate::kept::{digest, EMPTY};
    use core::ptr::addr_of_mut;

    /// Entries of 8 bytes: what was read, and its frame's number in the low 8
    /// bits of the second word.
    struct Seen<const N: usize>([[u32; 2]; N]);
    impl<const N: usize> Seen<N> {
        /// How many frames ago this was there, and puts it there now.
        fn look(&mut self, key: u32, value: u32, frame: u32) -> u32 {
            let value = value & !255;
            let at = &mut self.0[(key ^ key >> 13) as usize % N];
            let ago = if at[0] == key && at[1] & !255 == value { frame.wrapping_sub(at[1]) & 255 } else { 255 };
            *at = [key, value | frame & 255];
            ago
        }
    }
    struct State {
        clock: Option<extern "C" fn() -> u32>, now: Section, since: u32, frame: u32,
        times: [u32; SECTIONS], counts: [u32; COUNTS],
        /// What tells a kind apart, plus one, its draws, vertices, calls of the backend and time.
        kinds: [[u32; 5]; KINDS],
        reasons: [[u32; 3]; Fallback::Count as usize], reason: Fallback,
        places: Seen<2048>, contents: Seen<2048>, lists: Seen<4096>, words: Seen<4096>, states: Seen<512>,
    }
    static mut STATE: State = State { clock: None, now: Section::Outside, since: 0, frame: 2, times: [0; SECTIONS], counts: [0; COUNTS],
        kinds: [[0; 5]; KINDS],
        reasons: [[0; 3]; Fallback::Count as usize], reason: Fallback::Unclassified,
        places: Seen([[0; 2]; 2048]), contents: Seen([[0; 2]; 2048]), lists: Seen([[0; 2]; 4096]), words: Seen([[0; 2]; 4096]), states: Seen([[0; 2]; 512]) };
    /// One thread runs the front end at a time.
    #[inline(always)] fn state() -> &'static mut State { unsafe { &mut *addr_of_mut!(STATE) } }
    fn change(s: &mut State, to: Section) -> Section {
        let Some(clock) = s.clock else { return to };
        let now = clock();
        let from = core::mem::replace(&mut s.now, to);
        s.times[from as usize] = s.times[from as usize].wrapping_add(now.wrapping_sub(s.since));
        s.counts[Count::Switches as usize] += 1;
        s.since = now;
        from
    }
    pub(crate) struct Within(Section);
    impl Drop for Within { fn drop(&mut self) { change(state(), self.0); } }
    pub(crate) fn section(to: Section) -> Within { Within(change(state(), to)) }
    #[inline(always)] pub(crate) fn count(what: Count, n: u32) { let c = &mut state().counts[what as usize]; *c = c.wrapping_add(n); }

    /// While it lives, what `Section::Vertices` takes is a draw of this kind's.
    pub(crate) struct Why(Fallback);
    impl Drop for Why { fn drop(&mut self) { state().reason = self.0; } }
    pub(crate) fn fallback(why: impl FnOnce() -> Fallback) -> Why {
        Why(core::mem::replace(&mut state().reason, why()))
    }
    pub(crate) struct Kind { slot: usize, time: u32, calls: u32, reason: Option<Fallback>, vertices: u32 }
    pub(crate) fn kind(key: impl FnOnce() -> u32, vertices: u32) -> Kind {
        let (s, key) = (state(), key().wrapping_add(1));
        let slot = s.kinds.iter().position(|k| k[0] == key || k[0] == 0).unwrap_or(KINDS - 1);
        let k = &mut s.kinds[slot];
        if k[0] == 0 { k[0] = key; }
        k[1] += 1;
        k[2] += vertices;
        change(s, s.now);
        let bits = key - 1;
        let reason = ((3..=5).contains(&(bits >> 12 & 7)) && bits & (1 << 15) == 0 && bits & (1 << 17) != 0).then_some(s.reason);
        Kind { slot, time: s.times[Section::Vertices as usize], calls: s.counts[Count::Backend as usize], reason, vertices }
    }
    impl Drop for Kind {
        fn drop(&mut self) {
            let s = state();
            change(s, s.now);
            let k = &mut s.kinds[self.slot];
            k[3] = k[3].wrapping_add(s.counts[Count::Backend as usize].wrapping_sub(self.calls));
            let ticks = s.times[Section::Vertices as usize].wrapping_sub(self.time);
            k[4] = k[4].wrapping_add(ticks);
            if let Some(reason) = self.reason {
                let [draws, vertices, time] = &mut s.reasons[reason as usize];
                *draws = draws.wrapping_add(1);
                *vertices = vertices.wrapping_add(self.vertices);
                *time = time.wrapping_add(ticks);
            }
        }
    }

    fn short(d: [u32; 4]) -> [u32; 2] { [d[0] ^ d[1].rotate_left(11), d[2] ^ d[3].rotate_left(17)] }
    /// Notes bytes read at this address; `first` is the first of their counts.
    pub(crate) fn read(first: Count, address: u32, bytes: &[u8]) {
        let s = state();
        if s.clock.is_none() { return }
        let _counting = section(Section::Counting);
        let (n, first) = (bytes.len() as u32, first as usize);
        let [a, b] = short(digest(EMPTY, bytes));
        let list = first == Count::List as usize;
        let place = address.wrapping_mul(0x9e37_79b1) ^ n;
        let (here, anywhere) = if list { (s.lists.look(place, a ^ b, s.frame), s.words.look(a, b, s.frame)) }
            else { (s.places.look(place, a ^ b, s.frame), s.contents.look(a ^ n, b, s.frame)) };
        s.counts[first] += n;
        if here <= 1 { s.counts[first + 1] += n; }
        if anywhere <= 2 { s.counts[first + 2] += n; }
        if anywhere == 0 { s.counts[first + 3] += n; }
    }
    /// Notes the registers a mesh is drawn with, but for those that say where
    /// its vertices are.
    pub(crate) fn registers(ge: &nativeres_core::ge_state::GeState) {
        let s = state();
        if s.clock.is_none() { return }
        let _counting = section(Section::Counting);
        let mut all = [0u32; 256];
        for (i, to) in all.iter_mut().enumerate() { if !matches!(i, 0..=4 | 0x08..=0x14) { *to = ge.register(i as u8); } }
        let bytes = |p: *const u32, n: usize| unsafe { core::slice::from_raw_parts(p.cast::<u8>(), 4*n) };
        let d = digest(EMPTY, bytes(all.as_ptr(), 256));
        let m = &ge.matrices;
        let d = digest(d, unsafe { core::slice::from_raw_parts(m as *const _ as *const u8, core::mem::size_of_val(m)) });
        let [a, b] = short(d);
        let ago = s.states.look(a, b, s.frame);
        s.counts[Count::States as usize] += 1;
        if ago <= 2 { s.counts[Count::StatesFound as usize] += 1; }
        if ago == 0 { s.counts[Count::StatesNow as usize] += 1; }
    }
    #[no_mangle]
    pub unsafe extern "C" fn ge_profile_clock(clock: Option<extern "C" fn() -> u32>) { let s = state(); s.clock = clock; s.now = Section::Outside; if let Some(c) = clock { s.since = c(); } }
    #[no_mangle]
    pub unsafe extern "C" fn ge_profile_frame() { let s = state(); s.frame = s.frame.wrapping_add(1); }
    #[no_mangle]
    pub unsafe extern "C" fn ge_profile_take(out: *mut u32) {
        let s = state();
        change(s, Section::Outside);
        for (i, n) in s.times.iter().chain(&s.counts).enumerate() { *out.add(i) = *n; }
        s.times = [0; SECTIONS]; s.counts = [0; COUNTS];
    }
    #[no_mangle]
    pub unsafe extern "C" fn ge_profile_kinds(out: *mut u32) {
        let s = state();
        for (i, n) in s.kinds.iter().flatten().enumerate() { *out.add(i) = *n; }
        s.kinds = [[0; 5]; KINDS];
    }
    #[no_mangle]
    pub unsafe extern "C" fn ge_profile_fallbacks(out: *mut u32) {
        let s = state();
        for (i, n) in s.reasons.iter().flatten().enumerate() { *out.add(i) = *n; }
        s.reasons = [[0; 3]; Fallback::Count as usize];
    }
}
pub(crate) use with::*;
#[cfg(not(feature = "profile"))]
mod nothing {
    #[inline(always)] pub(crate) fn read(_: super::Count, _: u32, _: &[u8]) {}
    #[inline(always)] pub(crate) fn registers(_: &nativeres_core::ge_state::GeState) {}
}
#[cfg(not(feature = "profile"))]
pub(crate) use nothing::*;
