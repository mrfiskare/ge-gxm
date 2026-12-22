//! Where a backend keeps decoded textures: which place in its memory a new one
//! gets, and which older ones make room for it.
//!
//! A game goes through its textures in much the same order in every frame. Once
//! they take more room than there is, making room with the one unused for
//! longest throws each of them out shortly before it is drawn again, and all of
//! them are decoded in every frame. So half of the memory is for residents,
//! which only make room once a whole frame has gone by without them. What finds
//! no place among them takes turns in the other half, the lane, the oldest
//! first: it has to be large enough for what one frame goes back to.
// SPDX-License-Identifier: GPL-3.0-or-later
use super::{free, malloc};

/// A kept texture (GeHeld in room.h).
#[repr(C)]
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct Held {
    pub serial: u32, pub at: u32, pub size: u32,
    /// The last scene that samples it, for the backend to say.
    pub used: u32,
    /// The last frame that asked for it.
    frame: u32,
}
const NONE: Held = Held { serial: 0, at: 0, size: 0, used: 0, frame: 0 };

/// As many as the front end knows textures (`Kept`), and how many of them may
/// be in the lane.
const RESIDENTS: usize = super::kept::COUNT;
const LANE: usize = 256;
/// Every place starts at a multiple of this, as GXM wants palettes.
const ALIGN: u32 = 64;

/// Places in one stretch of memory, in the order they lie in: from `first` on,
/// around the end of `order`.
pub struct Room {
    held: [Held;RESIDENTS+LANE],
    /// The residents, by where they are.
    order: [u16;RESIDENTS],
    residents: usize,
    /// The lane: a ring over the slots behind the residents'.
    first: usize,
    passing: usize,
    /// Where the lane starts, where it is free, and where it ends.
    lane: u32,
    end: u32,
    bytes: u32,
    /// The slot found last.
    last: usize,
    frame: u32,
}

/// What `take` found.
#[derive(Debug,PartialEq)]
pub enum Place { At(usize), Wait(usize), TooLarge }

/// Whether scene `done` is `used` or a later one.
fn over(done: u32, used: u32) -> bool { done.wrapping_sub(used) as i32 >= 0 }

impl Room {
    /// `largest`: what any texture takes at most, which the lane has room for.
    pub const fn new(bytes: u32, largest: u32) -> Self {
        let bytes = bytes & !(ALIGN-1);
        let half = bytes/2 & !(ALIGN-1);
        let lane = if half > largest { half } else { largest.next_multiple_of(ALIGN) };
        let lane = if lane < bytes { bytes-lane } else { 0 };
        Self { held: [NONE;RESIDENTS+LANE], order: [0;RESIDENTS], residents: 0, first: 0, passing: 0, lane, end: lane, bytes, last: 0, frame: 0 }
    }
    pub fn next_frame(&mut self) { self.frame = self.frame.wrapping_add(1); }
    /// The slot of this texture, which this frame then uses.
    pub fn find(&mut self, serial: u32) -> Option<usize> {
        if serial == 0 { return None }
        if self.held[self.last].serial != serial { self.last = self.held.iter().position(|held| held.serial == serial)?; }
        self.held[self.last].frame = self.frame;
        Some(self.last)
    }
    fn fill(&mut self, slot: usize, serial: u32, at: u32, size: u32, done: u32) -> Place {
        self.held[slot] = Held { serial, at, size, used: done, frame: self.frame };
        self.last = slot;
        Place::At(slot)
    }
    /// A place for a texture there is none for yet. `done` is the last scene
    /// the GPU has finished. `Wait` names one that has to be finished first.
    pub fn take(&mut self, serial: u32, size: u32, done: u32) -> Place {
        let Some(size) = size.checked_next_multiple_of(ALIGN).filter(|&size| size <= self.bytes-self.lane) else { return Place::TooLarge };
        if let Some((index, at)) = self.beside(size).or_else(|| self.stale(size, done)) {
            let slot = (0..RESIDENTS).find(|&slot| self.held[slot].serial == 0).unwrap();
            self.order.copy_within(index..self.residents, index+1);
            self.order[index] = slot as u16;
            self.residents += 1;
            return self.fill(slot, serial, at, size, done);
        }
        loop {
            if let Some(at) = self.in_lane(size) {
                let slot = RESIDENTS + (self.first+self.passing)%LANE;
                self.passing += 1;
                self.end = at+size;
                return self.fill(slot, serial, at, size, done);
            }
            let oldest = RESIDENTS+self.first;
            if !over(done, self.held[oldest].used) { return Place::Wait(oldest) }
            self.held[oldest] = NONE;
            self.first = (self.first+1)%LANE;
            self.passing -= 1;
        }
    }
    /// Free memory between the residents: which would come after it, and where.
    fn beside(&self, size: u32) -> Option<(usize,u32)> {
        if self.residents == RESIDENTS { return None }
        let mut from = 0;
        for (index, &slot) in self.order[..self.residents].iter().enumerate() {
            let held = &self.held[slot as usize];
            if held.at-from >= size { return Some((index, from)) }
            from = held.at+held.size;
        }
        (self.lane-from >= size).then_some((self.residents, from))
    }
    /// The same after removing residents side by side that neither this frame
    /// nor the one before has used: those whose last use is longest ago.
    fn stale(&mut self, size: u32, done: u32) -> Option<(usize,u32)> {
        let mut best: Option<(u32,usize,usize,u32)> = None;
        let mut from = 0;
        for start in 0..self.residents {
            let mut age = u32::MAX;
            for index in start..self.residents {
                let held = &self.held[self.order[index] as usize];
                age = age.min(self.frame.wrapping_sub(held.frame));
                if age < 2 || !over(done, held.used) || best.is_some_and(|best| best.0 >= age) { break }
                let end = self.order[..self.residents].get(index+1).map_or(self.lane, |&next| self.held[next as usize].at);
                if end-from >= size { best = Some((age, start, index+1, from)); break }
            }
            let held = &self.held[self.order[start] as usize];
            from = held.at+held.size;
        }
        let (_, start, end, at) = best?;
        for index in start..end { self.held[self.order[index] as usize] = NONE; }
        self.order.copy_within(end..self.residents, start);
        self.residents -= end-start;
        Some((start, at))
    }
    /// Free memory in the lane behind the newest there.
    fn in_lane(&self, size: u32) -> Option<u32> {
        if self.passing == 0 { return Some(self.lane) }
        if self.passing == LANE { return None }
        let oldest = self.held[RESIDENTS+self.first].at;
        // Where the two meet, the lane is full.
        if self.end <= oldest { return (oldest-self.end >= size).then_some(self.end) }
        if self.bytes-self.end >= size { return Some(self.end) }
        (oldest-self.lane >= size).then_some(self.lane)
    }
    /// The GPU has drawn all there is, and counts its scenes anew.
    pub fn idle(&mut self) { for held in &mut self.held { held.used = 0; } }
}

#[no_mangle]
pub extern "C" fn ge_room_create(bytes: u32, largest: u32) -> *mut Room {
    let room = unsafe { malloc(core::mem::size_of::<Room>()) }.cast::<Room>();
    if !room.is_null() { unsafe { room.write(Room::new(bytes, largest)); } }
    room
}
#[no_mangle]
pub unsafe extern "C" fn ge_room_destroy(room: *mut Room) { free(room.cast()); }
#[no_mangle]
pub unsafe extern "C" fn ge_room_frame(room: *mut Room) { (*room).next_frame(); }
#[no_mangle]
pub unsafe extern "C" fn ge_room_idle(room: *mut Room) { (*room).idle(); }
#[no_mangle]
pub unsafe extern "C" fn ge_room_find(room: *mut Room, serial: u32) -> *mut Held {
    let room = &mut *room;
    match room.find(serial) { Some(slot) => &mut room.held[slot], None => core::ptr::null_mut() }
}
#[no_mangle]
pub unsafe extern "C" fn ge_room_take(room: *mut Room, serial: u32, size: u32, done: u32, held: *mut *mut Held) -> i32 {
    let room = &mut *room;
    let (slot, result) = match room.take(serial, size, done) { Place::At(slot) => (slot,0), Place::Wait(slot) => (slot,1), Place::TooLarge => return -6 };
    *held = &mut room.held[slot];
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Room {
        /// As a backend asks: whether it had to be given the texture.
        fn draw(&mut self, serial: u32, size: u32, scene: u32, done: &mut u32) -> bool {
            let new = self.find(serial).is_none();
            let slot = match self.find(serial) {
                Some(slot) => slot,
                None => loop { match self.take(serial, size, *done) {
                    Place::At(slot) => break slot,
                    Place::Wait(slot) => { assert!(!over(*done, self.held[slot].used)); *done = self.held[slot].used; }
                    Place::TooLarge => panic!("{size}"),
                } },
            };
            self.held[slot].used = scene;
            new
        }
        /// No two places overlap, and all are inside.
        fn check(&self) {
            let mut all: Vec<_> = self.held.iter().filter(|held| held.serial != 0).map(|held| (held.at, held.at+held.size)).collect();
            assert_eq!(all.len(), self.residents+self.passing);
            all.sort();
            assert!(all.iter().all(|place| place.0%ALIGN == 0 && place.1 <= self.bytes));
            assert!(all.windows(2).all(|two| two[0].1 <= two[1].0), "{all:?}");
            assert!(self.order[..self.residents].windows(2).all(|two| self.held[two[0] as usize].at < self.held[two[1] as usize].at));
        }
    }
    const KIB: u32 = 1024;

    /// More than there is room for, in the same order in each frame: all but
    /// what is over stays. The oldest making room, none would.
    #[test]
    fn what_is_drawn_in_every_frame_stays() {
        let mut room = Room::new(6*KIB*KIB, 2*KIB*KIB);
        let mut done = 0;
        for frame in 1..6 {
            room.next_frame();
            let new = (1..=70).filter(|&serial| room.draw(serial, 100*KIB, frame, &mut done)).count();
            room.check();
            assert_eq!(new, if frame == 1 { 70 } else { 40 }, "frame {frame}");
        }
        // As much as fits always stays.
        let mut room = Room::new(6*KIB*KIB, 2*KIB*KIB);
        for frame in 1..6 {
            room.next_frame();
            let new = (1..=60).filter(|&serial| room.draw(serial, 100*KIB, frame, &mut done)).count();
            assert_eq!(new, if frame == 1 { 60 } else { 0 }, "frame {frame}");
        }
    }
    #[test]
    fn what_no_frame_uses_any_more_makes_room() {
        let mut room = Room::new(6*KIB*KIB, 2*KIB*KIB);
        for frame in 1..10 {
            let mut done = frame-1;
            room.next_frame();
            // Another scene of the game from frame 4 on.
            let from = if frame < 4 { 1 } else { 101 };
            let new = (from..from+50).filter(|&serial| room.draw(serial, 100*KIB, frame, &mut done)).count();
            room.check();
            match frame { 1 | 4 => assert_eq!(new, 50), 2 | 3 | 7.. => assert_eq!(new, 0, "frame {frame}"), _ => {} }
        }
    }
    /// Nothing the GPU may still read is given away, and waiting is asked for
    /// only where nothing else is free.
    #[test]
    fn what_the_gpu_reads_stays() {
        let mut room = Room::new(4*KIB*KIB, KIB*KIB);
        room.next_frame();
        let mut done = 0;
        for serial in 1..=4 { room.draw(serial, KIB*KIB, 1, &mut done); }
        assert_eq!(done, 0);
        for _ in 0..3 { room.next_frame(); }
        assert_eq!(room.take(5, KIB*KIB, 0), Place::Wait(RESIDENTS));
        assert_eq!(room.take(5, KIB*KIB, 1), Place::At(0));
        assert_eq!(room.take(6, 2*KIB*KIB+1, 1), Place::TooLarge);
        room.idle();
        assert!(matches!(room.take(6, KIB*KIB, 0), Place::At(_)));
        room.check();
    }
    #[test]
    fn places_never_overlap() {
        for (bytes, seed) in [(3*KIB*KIB,1u32),(6*KIB*KIB,2),(2*KIB*KIB+2*KIB,3),(8*KIB*KIB+100,4)] {
            let mut state = seed;
            let mut next = |n: u32| { state = state.wrapping_mul(1664525).wrapping_add(1013904223); (state>>8) % n };
            let mut room = Room::new(bytes, 2*KIB*KIB+KIB);
            let (mut done, mut scene) = (u32::MAX-200, u32::MAX-200);
            for _ in 0..400 {
                room.next_frame();
                for _ in 0..next(60) {
                    if next(20) == 0 { scene = scene.wrapping_add(1); }
                    let serial = 1+next(900);
                    // Each has the same size whenever it is drawn.
                    let size = 1 + (serial.wrapping_mul(0x9e37_79b1)>>12) % if serial%50 == 0 { 2*KIB*KIB } else { 40*KIB };
                    room.draw(serial, size, scene, &mut done);
                }
                room.check();
                if next(3) != 0 { done = scene; }
            }
        }
    }
    #[test]
    fn many_small_textures_run_out_of_places_not_of_memory() {
        let mut room = Room::new(6*KIB*KIB, 2*KIB*KIB);
        let mut done = 0;
        for frame in 1..5 {
            room.next_frame();
            for serial in 1..=1000 { room.draw(serial, 64, frame, &mut done); }
            room.check();
        }
        assert_eq!((room.residents, room.passing), (RESIDENTS,LANE));
    }
}
