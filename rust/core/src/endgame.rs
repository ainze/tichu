//! The Endgame Solver (ADR-0052): exact play once two seats hold cards.
//!
//! The two are opponents (partners out first and second end the Round), and the other
//! hand is exactly the unseen cards, so nothing is hidden. Alpha-beta over `Round`:
//! Bomb Windows, the Dragon give and the Wish inside the tree are the engine's own.
//! Values are the points still to come, team 0 minus team 1.

use crate::cards::*;
use crate::engine::{Action, Pending, Round, View};
use crate::search::world;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const INF: i32 = 10_000;
/// Positions one Decision may look at: about half a second.
pub const LIMIT: u64 = 900_000;
/// Entries kept, just under what fits 2^20 slots: 18 MB, 27 MB while growing to it.
const MAX_ENTRIES: usize = 900_000;

/// The keys are hashes already.
#[derive(Default)]
struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = k;
    }
}

/// Keeps what it has worked out, so later Decisions of one Round are mostly lookups.
/// Not for another Round: the Tichu Calls are not part of a position.
pub struct Solver {
    /// Lower and upper bound per position.
    table: HashMap<u64, (i16, i16), BuildHasherDefault<KeyHasher>>,
    nodes: u64,
    limit: u64,
}

impl Default for Solver {
    fn default() -> Self {
        Solver::new(LIMIT)
    }
}

/// Whether this Decision can be solved: the seat holds cards, one other seat does, and
/// it is not a Bomb Window (those keep the policy's answer, as in Value Search).
pub fn is_solvable(v: &View) -> bool {
    is_open(v) && !v.public.is_bomb_window_seat(v.seat)
}

/// Whether nothing is hidden from this seat: it and one opponent hold the last cards.
pub fn is_open(v: &View) -> bool {
    let p = v.public;
    // Who went out first decides where points go: without it nothing can be solved.
    let &[first, second] = p.out_order.get() else { return false };
    v.hand != 0
        && first % 2 != second % 2
        && (0..4).all(|s| (p.hand_sizes[s as usize] == 0) == (s == first || s == second))
        && !matches!(p.pending, Pending::Schupfen(_))
}

/// The one deal that fits an open view.
pub fn open_round(v: &View) -> Round {
    let mut hands = [0; 4];
    hands[v.seat as usize] = v.hand;
    let other = (0..4).find(|s| *s != v.seat as usize && v.public.hand_sizes[*s] > 0);
    hands[other.expect("two seats with cards")] = ALL_CARDS & !v.hand & !v.public.played();
    Round::new(world(v, hands))
}

fn diff(r: &Round) -> i32 {
    r.game.public.scores[0] - r.game.public.scores[1]
}

/// The state after `a`, the points it gained, and whether the Round is over.
fn after(r: &Round, a: Action) -> (Round, i32, bool) {
    let mut next = r.clone();
    let done = next.apply(a);
    let gained = diff(&next) - diff(r);
    (next, gained, done)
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

/// Every move of the next actor; of the ways to play one thing that leave equal hands, one.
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

fn key(r: &Round) -> u64 {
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
    (k >> 64) as u64 ^ k as u64
}

impl Solver {
    pub fn new(limit: u64) -> Self {
        Solver { table: HashMap::default(), nodes: 0, limit }
    }

    /// Positions looked at for the last Decision, and positions kept.
    pub fn work(&self) -> (u64, usize) {
        (self.nodes, self.table.len())
    }

    /// An exactly best move for a solvable view: `preferred` if it is one, else the
    /// first such in `ranked`. None when the limit came first.
    pub fn choose(&mut self, v: &View, preferred: Action, ranked: &[Action]) -> Option<Action> {
        let found = self.best(&open_round(v), preferred, ranked);
        if found.is_none() {
            self.table = HashMap::default();
        }
        found
    }

    fn best(&mut self, r: &Round, preferred: Action, ranked: &[Action]) -> Option<Action> {
        self.nodes = 0;
        let value = self.search(r, -INF, INF)?;
        let maximise = r.next_actor().0 % 2 == 0;
        for a in std::iter::once(preferred).chain(ranked.iter().copied()).chain(moves(r)) {
            let (next, gained, done) = after(r, a);
            // Is it worth `value`? It cannot be worth more.
            let rest = value - gained;
            let (alpha, beta) = if maximise { (rest - 1, rest) } else { (rest, rest + 1) };
            let v = if done { 0 } else { self.search(&next, alpha, beta)? };
            if if maximise { v >= rest } else { v <= rest } {
                return Some(a);
            }
        }
        unreachable!("no move is worth the value of the position")
    }

    /// Points still to come after `r` under best play, or None past the limit.
    pub fn value(&mut self, r: &Round) -> Option<i32> {
        self.nodes = 0;
        self.search(r, -INF, INF)
    }

    fn search(&mut self, r: &Round, mut alpha: i32, mut beta: i32) -> Option<i32> {
        self.nodes += 1;
        if self.nodes > self.limit {
            return None;
        }
        let options = moves(r);
        if options.len() == 1 {
            let (next, g, done) = after(r, options[0]);
            return Some(g + if done { 0 } else { self.search(&next, alpha - g, beta - g)? });
        }
        let k = key(r);
        let (lo, hi) = self.table.get(&k).map_or((-INF, INF), |e| (e.0 as i32, e.1 as i32));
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
            let (next, g, done) = after(r, a);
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
        if self.table.len() >= MAX_ENTRIES {
            self.table.clear();
        }
        let e = self.table.entry(k).or_insert((-INF as i16, INF as i16));
        if best > a0 {
            e.0 = e.0.max(best as i16);
        }
        if best < b0 {
            e.1 = e.1.min(best as i16);
        }
        Some(best)
    }
}
