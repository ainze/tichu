//! Exact play with all hands known: team against team to the end of the round
//! (throwaway measurement for docs/notes/2026-12-20-endgame-solver.md).
//!
//! Alpha-beta over `Round`, so Bomb Windows, the Dragon gift and wishes are the
//! engine's own. Values are the points still to come, team 0 minus team 1.

use crate::cards::*;
use crate::engine::{Action, Pending, Round};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const INF: i32 = 10_000;

#[derive(Default)]
pub struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u128(&mut self, k: u128) {
        self.0 = (k >> 64) as u64 ^ k as u64;
    }
}

#[derive(Default)]
pub struct Solver {
    /// Lower and upper bound per state.
    table: HashMap<u128, (i32, i32), BuildHasherDefault<KeyHasher>>,
    pub nodes: u64,
    pub limit: u64,
}

pub fn diff(r: &Round) -> i32 {
    r.game.public.scores[0] - r.game.public.scores[1]
}

fn has_flush(hand: Cards) -> bool {
    let four = (2..=14).filter(|r| of_rank(hand, *r).count_ones() == 4).count() as u32;
    bomb_count(hand) > four
}

/// Equal for hands that play the same: suits only matter with a straight flush.
fn shape(hand: Cards) -> u64 {
    if has_flush(hand) {
        return hand | 1 << 63;
    }
    let special = hand >> 52;
    (2..=14).fold(special, |k, r| k << 3 | of_rank(hand, r).count_ones() as u64)
}

fn mix(k: u128, x: u64) -> u128 {
    const M: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;
    let k = (k ^ x as u128).wrapping_mul(M);
    k ^ (k >> 61)
}

/// Every move of the next actor, ways to play one thing that leave like hands once.
pub fn moves(r: &Round) -> Vec<Action> {
    let (actor, _) = r.next_actor();
    let g = &r.game;
    match g.public.pending {
        Pending::Wish(_) => {
            // A wish nobody can fulfil is no wish.
            let held: Cards = g.hands.iter().fold(0, |m, h| m | h);
            let mut out = vec![Action::Wish(0)];
            out.extend((2..=14).filter(|r| of_rank(held, *r) != 0).map(Action::Wish));
            out
        }
        Pending::Dragon { winner, .. } => {
            vec![Action::Dragon((winner + 1) % 4), Action::Dragon((winner + 3) % 4)]
        }
        Pending::Schupfen(_) => panic!("cards not exchanged"),
        Pending::None => {
            let v = g.view(actor);
            let mut plays = Vec::new();
            let pass = v.legal_plays(&mut plays);
            let mut seen = Vec::with_capacity(plays.len());
            let window = v.public.is_bomb_window_seat(actor);
            let mut out = Vec::with_capacity(plays.len() + 1);
            // Most cards first: going out soonest is the likeliest refutation.
            plays.sort_by_key(|c| (c.is_bomb(), std::cmp::Reverse(c.cards.count_ones()), c.rank));
            for c in plays {
                let id = (c.kind, c.rank, c.len, c.aux, shape(v.hand & !c.cards));
                if !seen.contains(&id) {
                    seen.push(id);
                    out.push(if window { Action::Bomb(actor, c) } else { Action::Play(c) });
                }
            }
            if pass {
                out.push(Action::Pass);
            }
            out
        }
    }
}

/// Whether two actions are the same move up to suits.
pub fn same(r: &Round, a: &Action, b: &Action) -> bool {
    let hand = r.game.hands[r.next_actor().0 as usize];
    match (a, b) {
        (Action::Play(x), Action::Play(y)) | (Action::Bomb(_, x), Action::Bomb(_, y)) => {
            (x.kind, x.rank, x.len, x.aux, shape(hand & !x.cards))
                == (y.kind, y.rank, y.len, y.aux, shape(hand & !y.cards))
        }
        (Action::Wish(x), Action::Wish(y)) => {
            let held: Cards = r.game.hands.iter().fold(0, |m, h| m | h);
            let real = |w: u8| if w != 0 && of_rank(held, w) != 0 { w } else { 0 };
            real(*x) == real(*y)
        }
        _ => a == b,
    }
}

fn key(r: &Round) -> u128 {
    let p = &r.game.public;
    let (actor, _) = r.next_actor();
    let mut k = 0x9E37_79B9u128;
    for h in r.game.hands {
        k = mix(k, shape(h));
    }
    let top = p.trick.top.map_or(0, |t| {
        1 | (t.kind as u64) << 1 | (t.rank as u64) << 5 | (t.len as u64) << 12
            | (t.is_single(DRAGON) as u64) << 17
    });
    let pending = match p.pending {
        Pending::None => 0,
        Pending::Wish(s) => 1 + s as u64,
        Pending::Dragon { winner, points } => (8 + winner as u64) | ((points + 100) as u64) << 4,
        Pending::Schupfen(_) => 7,
    };
    k = mix(k, top | (p.trick.leader.map_or(7, |l| l) as u64) << 20
        | (p.trick.passes as u64) << 24 | (actor as u64) << 28 | (p.current as u64) << 30
        | (p.wish as u64) << 32 | ((p.trick.points + 100) as u64) << 36);
    k = mix(k, pending | r.window_key() << 20);
    // Who is out, and the points that can still change sides: the last seat's tricks
    // go to the first seat out, and a slam cancels all of them.
    let out = p.out_order.get();
    let order = out.iter().fold(1u64, |m, s| m << 3 | *s as u64);
    k = mix(k, order);
    let slam_open = match out {
        [] => true,
        [f] => p.hand_sizes[(*f as usize + 2) % 4] > 0,
        _ => false,
    };
    for s in 0..4 {
        let moves_side = out.first().is_none_or(|f| f % 2 != s as u8 % 2);
        let counts = slam_open || (moves_side && p.hand_sizes[s] > 0);
        k = mix(k, if counts { (p.round_points[s] + 200) as u64 } else { 0 });
    }
    k
}

impl Solver {
    pub fn new(limit: u64) -> Self {
        Solver { limit, ..Default::default() }
    }

    /// Points still to come after `r` under best play, or None past the node limit.
    pub fn value(&mut self, r: &Round) -> Option<i32> {
        self.search(r, -INF, INF)
    }

    /// The exact value of `a` from here, its own points included.
    pub fn value_of(&mut self, r: &Round, a: Action) -> Option<i32> {
        let mut next = r.clone();
        let before = diff(r);
        let done = next.apply(a);
        let gained = diff(&next) - before;
        Some(gained + if done { 0 } else { self.value(&next)? })
    }

    /// Every move with its exact value.
    pub fn all(&mut self, r: &Round) -> Option<Vec<(Action, i32)>> {
        moves(r).into_iter().map(|a| Some((a, self.value_of(r, a)?))).collect()
    }

    fn search(&mut self, r: &Round, mut alpha: i32, mut beta: i32) -> Option<i32> {
        self.nodes += 1;
        if self.nodes > self.limit {
            return None;
        }
        let options = moves(r);
        if options.len() == 1 {
            let mut next = r.clone();
            let before = diff(r);
            let done = next.apply(options[0]);
            let g = diff(&next) - before;
            return Some(g + if done { 0 } else { self.search(&next, alpha - g, beta - g)? });
        }
        let k = key(r);
        let (lo, hi) = self.table.get(&k).copied().unwrap_or((-INF, INF));
        if lo >= beta || lo == hi {
            return Some(lo);
        }
        if hi <= alpha {
            return Some(hi);
        }
        alpha = alpha.max(lo);
        beta = beta.min(hi);
        let (a0, b0) = (alpha, beta);
        let maximise = r.next_actor().0 % 2 == 0;
        let mut best = if maximise { -INF } else { INF };
        for a in options {
            let mut next = r.clone();
            let before = diff(r);
            let done = next.apply(a);
            let g = diff(&next) - before;
            let v = g + if done { 0 } else { self.search(&next, alpha - g, beta - g)? };
            if maximise {
                best = best.max(v);
                alpha = alpha.max(v);
            } else {
                best = best.min(v);
                beta = beta.min(v);
            }
            if alpha >= beta {
                break;
            }
        }
        if self.table.len() > 8_000_000 {
            self.table = Default::default();
        }
        let e = self.table.entry(k).or_insert((-INF, INF));
        if best > a0 {
            e.0 = e.0.max(best);
        }
        if best < b0 {
            e.1 = e.1.min(best);
        }
        Some(best)
    }
}
