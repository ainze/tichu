//! The net input (featurizer v8, ADR-0046): 965 features seen from the acting seat.

use crate::cards::*;
use crate::engine::{Pending, View};
use crate::net::SparseInput;

pub const FEATURIZER_VERSION: &str = "v8";
pub const FEATURES: usize = 965;

/// Ratios are computed in f64 and rounded once, as the training code does.
#[inline]
fn num(out: &mut SparseInput, at: usize, x: f64) {
    if x != 0.0 {
        out.push(at, x as f32);
    }
}

fn set(out: &mut SparseInput, at: usize, cards: Cards) {
    iter(cards).for_each(|c| out.push(at + c as usize, 1.0));
}

/// `to_act` is the seat the features report as having the turn.
pub fn featurize(v: &View, to_act: u8, out: &mut SparseInput) {
    out.index.clear();
    out.value.clear();
    let p = v.public;
    let rel = |seat: u8| ((seat + 4 - v.seat) % 4) as usize;
    let seats = [0u8, 1, 2, 3].map(|o| (v.seat + o) % 4);
    let mut at = 0;

    set(out, at, v.hand);
    at += 56;
    for (i, s) in seats.iter().enumerate() {
        num(out, at + i, p.hand_sizes[*s as usize] as f64 / 14.0);
    }
    at += 4;
    let start = p.scores_at_round_start();
    let team = v.seat as usize % 2;
    num(out, at, start[team] as f64 / 1000.0);
    num(out, at + 1, start[1 - team] as f64 / 1000.0);
    at += 2;
    for (i, s) in seats.iter().enumerate() {
        num(out, at + i, p.round_points[*s as usize] as f64 / 100.0);
    }
    at += 4;
    for (i, s) in p.out_order.get().iter().enumerate() {
        out.push(at + i * 4 + rel(*s), 1.0);
    }
    at += 16;
    for mask in [p.tichu, p.grand] {
        for (i, s) in seats.iter().enumerate() {
            num(out, at + i, (mask >> s & 1) as f64);
        }
        at += 4;
    }
    out.push(at + if p.wish == 0 { 13 } else { p.wish as usize - 2 }, 1.0);
    at += 15;
    out.push(at + rel(to_act), 1.0);
    at += 4;
    let phase = match p.pending {
        Pending::None => 0,
        Pending::Schupfen(_) => 1,
        Pending::Dragon { .. } => 2,
        Pending::Wish(_) => 3,
    };
    out.push(at + phase, 1.0);
    at += 5;
    if let Some(top) = &p.trick.top {
        trick_top(top, at, out);
    }
    at += 50;
    for (i, s) in seats.iter().enumerate() {
        num(out, at + i, (p.trick.passes >> s & 1) as f64);
    }
    at += 4;
    if let Some(l) = p.trick.leader {
        out.push(at + rel(l), 1.0);
    }
    at += 4;
    for s in seats {
        set(out, at, p.played_by[s as usize]);
        at += 56;
    }
    for c in v.received.iter().chain(&v.given) {
        if *c != NO_CARD {
            out.push(at + *c as usize, 1.0);
        }
        at += 56;
    }

    // Round-long facts about the other three seats.
    let h = &p.history;
    let others = [seats[1], seats[2], seats[3]].map(usize::from);
    for s in others {
        for (i, x) in h.declined_ctx[s].iter().enumerate() {
            num(out, at + i, *x as f64 / 14.0);
        }
        at += 18;
    }
    for s in others {
        for (i, x) in h.declined_counts[s].iter().enumerate() {
            num(out, at + i, (*x).min(10) as f64 / 10.0);
        }
        at += 6;
    }
    for s in others {
        for (i, x) in h.declined_lengths[s].iter().enumerate() {
            num(out, at + i, *x as f64 / 14.0);
        }
        at += 2;
    }
    for (i, s) in others.iter().enumerate() {
        num(out, at + i, h.declined_bomb[*s].min(5) as f64 / 5.0);
        num(out, at + 3 + i, h.declined_stake[*s].clamp(0, 25) as f64 / 25.0);
    }
    at += 6;
    for mask in [&h.wish_void, &h.wish_soft] {
        for s in others {
            for r in 0..13 {
                num(out, at + r, (mask[s] >> r & 1) as f64);
            }
            at += 13;
        }
    }
    for s in others {
        num(out, at, h.lead_summary[s][0] as f64 / 14.0);
        num(out, at + 1, h.lead_summary[s][1] as f64 / 14.0);
        num(out, at + 2, h.lead_high_single[s] as f64 / 14.0);
        at += 3;
    }
    for s in others {
        let [passes, decisions] = h.pass_stats[s];
        if decisions != 0 {
            num(out, at, passes as f64 / decisions as f64);
        }
        num(out, at + 1, decisions.min(20) as f64 / 20.0);
        at += 2;
    }
    if h.plays_so_far != 0 {
        for (c, i) in h.card_play_order.iter().enumerate() {
            num(out, at + c, *i as f64 / h.plays_so_far as f64);
        }
    }
    debug_assert_eq!(at + 56, FEATURES);
}

fn trick_top(top: &Combo, at: usize, out: &mut SparseInput) {
    let (primary, secondary, length, phoenix) = (at + 8, at + 23, at + 36, at + 49);
    out.push(at + top.kind as usize, 1.0);
    let rank = top.rank as usize;
    match top.kind {
        Kind::Single if rank == 50 => out.push(primary + 14, 1.0),
        Kind::Single if rank == 0 => {} // the Dog, never a top in play
        Kind::Single => out.push(primary + rank / 2 - 1, 1.0),
        _ => out.push(primary + rank - 1, 1.0),
    }
    if top.kind == Kind::FullHouse {
        out.push(secondary + top.aux as usize - 2, 1.0);
    }
    if top.len != 0 {
        out.push(length + top.len as usize - 2, 1.0);
    }
    if top.has_phoenix() {
        out.push(phoenix, 1.0);
    }
}
