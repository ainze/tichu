//! The play head's action space (v1): which of the 1,809 logits a play reads.

use crate::cards::{rank_of, Combo, Kind, DOG, DRAGON, MAHJONG, PHOENIX};
use std::sync::OnceLock;

pub const ACTION_SPACE_VERSION: &str = "v1";
pub const PLAY_ACTIONS: usize = 1809;
pub const PASS_INDEX: u16 = 1787;

struct Offsets {
    /// [length][start rank]
    pair_step: [[u16; 15]; 15],
    /// [start rank][length]
    straight: [[u16; 15]; 15],
    four: u16,
    /// [start rank][length], within one suit
    flush: [[u16; 15]; 15],
    flush_per_suit: u16,
    flush_at: u16,
}

fn offsets() -> &'static Offsets {
    static OFFSETS: OnceLock<Offsets> = OnceLock::new();
    OFFSETS.get_or_init(|| {
        let mut at = 69 + 26 + 26 + 468u16; // singles, pairs, triples, full houses
        let mut pair_step = [[0; 15]; 15];
        for len in 2..=13u16 {
            for start in 2..=15 - len {
                pair_step[len as usize][start as usize] = at;
                at += 1 + len;
            }
        }
        let mut straight = [[0; 15]; 15];
        for start in 1..=10u16 {
            for len in 5..=15 - start {
                straight[start as usize][len as usize] = at;
                at += 1 + len - (start == 1) as u16;
            }
        }
        let four = at;
        let flush_at = at + 13;
        let mut flush = [[0; 15]; 15];
        let mut n = 0;
        for start in 2..=10u16 {
            for len in 5..=15 - start {
                flush[start as usize][len as usize] = n;
                n += 1;
            }
        }
        assert_eq!(flush_at + 4 * n, PASS_INDEX);
        Offsets { pair_step, straight, four, flush, flush_per_suit: n, flush_at }
    })
}

/// The logit of a play, or None for the one play the space cannot name: the
/// Phoenix on a Mahjong.
pub fn play_index(c: &Combo) -> Option<u16> {
    let rank = c.rank as u16;
    let phoenix = c.has_phoenix() as u16;
    let o = offsets();
    Some(match c.kind {
        Kind::Single if c.aux == 1 => match rank / 2 {
            r @ 2..=14 => 56 + r - 2,
            _ => return None,
        },
        Kind::Single => match c.cards.trailing_zeros() as u8 {
            MAHJONG => 52,
            DOG => 53,
            DRAGON => 54,
            PHOENIX => 55,
            card => (rank_of(card) as u16 - 2) * 4 + card as u16 / 13,
        },
        Kind::Pair => 69 + (rank - 2) * 2 + phoenix,
        Kind::Triple => 95 + (rank - 2) * 2 + phoenix,
        Kind::FullHouse => {
            let pair = c.aux as u16;
            let nth = pair - 2 - (pair > rank) as u16;
            121 + (rank - 2) * 36 + nth * 3 + c.full_house_phoenix() as u16
        }
        Kind::PairStep => {
            let at = o.pair_step[c.len as usize][rank as usize];
            at + c.step_phoenix().map_or(0, |p| p as u16 + 1)
        }
        Kind::Straight => {
            let at = o.straight[rank as usize][c.len as usize];
            match c.aux as u16 {
                0 => at,
                p => at + p - rank + 1 - (rank == 1) as u16,
            }
        }
        Kind::FourBomb => o.four + rank - 2,
        Kind::StraightFlush => {
            let suit = c.cards.trailing_zeros() as u16 / 13;
            o.flush_at + suit * o.flush_per_suit + o.flush[rank as usize][c.len as usize]
        }
    })
}
