//! What a store is good for, and whether it can be trusted. Now and then what
//! it would have given is worked out as if it had nothing, and compared. A
//! store that was wrong once is not asked again.
// SPDX-License-Identifier: GPL-3.0-or-later

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tally {
    /// Draws that looked for something here, and that found it.
    pub asked: u32, pub found: u32,
    /// Of those, how many were worked out again, and came to something else.
    pub checked: u32, pub wrong: u32,
}
impl Tally {
    /// One of so many finds is checked.
    const EVERY: u32 = 64;
    pub const NONE: Self = Self { asked: 0, found: 0, checked: 0, wrong: 0 };
    pub fn trusted(&self) -> bool { self.wrong == 0 }
    /// Counts a find, and says whether to check it.
    pub fn check(&mut self) -> bool {
        self.found = self.found.wrapping_add(1);
        self.found % Self::EVERY == 0
    }
    /// What a check has come to. False if this was wrong.
    pub fn checked(&mut self, same: bool) -> bool {
        self.checked = self.checked.wrapping_add(1);
        self.wrong = self.wrong.saturating_add(u32::from(!same));
        same
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_store_is_checked_now_and_then_and_trusted_until_it_is_wrong() {
        let mut tally = Tally::NONE;
        let checks = (0..256).filter(|_| tally.check()).count();
        assert_eq!((tally.found, checks), (256, 4));
        assert!(tally.checked(true) && tally.trusted());
        assert!(!tally.checked(false) && !tally.trusted());
        tally.checked(true);
        assert!(!tally.trusted());
    }
}
