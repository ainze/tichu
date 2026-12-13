//! Replay rounds recorded by `parity/trace.py` and compare everything derived.
use std::collections::BTreeMap;
use tichu_service::actions::*;
use tichu_service::cards::*;
use tichu_service::engine::*;
use tichu_service::features::{featurize, FEATURES};
use tichu_service::net::SparseInput;

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
}

const KINDS: [Kind; 8] = [
    Kind::Single, Kind::Pair, Kind::Triple, Kind::FullHouse,
    Kind::PairStep, Kind::Straight, Kind::FourBomb, Kind::StraightFlush,
];

fn combo_bytes(c: &Combo, bomb: bool) -> [u8; 14] {
    let mut b = [0; 14];
    b[..5].copy_from_slice(&[c.kind as u8, c.rank, c.len, c.aux, bomb as u8]);
    b[6..].copy_from_slice(&c.cards.to_le_bytes());
    b
}

fn plain(kind: u8, a: [u8; 3]) -> [u8; 14] {
    let mut b = [0; 14];
    b[..4].copy_from_slice(&[kind, a[0], a[1], a[2]]);
    b
}

fn decode(b: &[u8], seat: u8) -> Action {
    match b[0] {
        8 => Action::Pass,
        9 => Action::Wish(b[1]),
        10 => Action::Dragon(b[1]),
        11 => Action::Schupfen([b[1], b[2], b[3]]),
        k => {
            let cards = u64::from_le_bytes(b[6..14].try_into().unwrap());
            let c = Combo { kind: KINDS[k as usize], rank: b[1], len: b[2], aux: b[3], cards };
            if b[4] == 1 { Action::Bomb(seat, c) } else { Action::Play(c) }
        }
    }
}

fn state_bytes(g: &Game) -> Vec<u8> {
    let (p, t, h) = (&g.public, &g.public.trick, &g.public.history);
    let mut v: Vec<i64> = vec![p.current as i64];
    v.extend(p.hand_sizes.map(i64::from));
    v.extend(p.scores.map(i64::from));
    v.extend([t.leader.map_or(-1, i64::from), t.passes as i64, t.points as i64, p.wish as i64]);
    v.extend(match p.pending {
        Pending::None => [0, 0, 0],
        Pending::Schupfen(s) => [1, s.iter().filter(|s| s[0] != NO_CARD).count() as i64, 0],
        Pending::Dragon { winner, points } => [2, winner as i64, points as i64],
        Pending::Wish(s) => [3, s as i64, 0],
    });
    v.extend(p.round_points.map(i64::from));
    let order = p.out_order.get();
    v.extend((0..4).map(|i| order.get(i).map_or(-1, |s| *s as i64)));
    v.extend([p.tichu as i64, p.grand as i64]);
    v.extend(p.played_by.iter().chain(&g.hands).map(|c| *c as i64));
    v.extend(g.received.iter().flatten().map(|c| *c as i64));
    v.extend(h.declined_ctx.iter().flatten().map(|x| *x as i64));
    v.extend(h.declined_counts.iter().flatten().map(|x| *x as i64));
    for rows in [&h.declined_lengths, &h.lead_summary, &h.pass_stats] {
        v.extend(rows.iter().flatten().map(|x| *x as i64));
    }
    for row in [&h.declined_stake, &h.declined_bomb, &h.lead_high_single] {
        v.extend(row.map(i64::from));
    }
    v.extend(h.card_play_order.map(i64::from));
    v.push(h.plays_so_far as i64);
    v.extend(h.wish_void.iter().chain(&h.wish_soft).map(|x| *x as i64));
    let mut out: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.extend(t.top.map_or([255; 14], |c| combo_bytes(&c, false)));
    out
}

fn main() {
    let mut bad: BTreeMap<&str, usize> = BTreeMap::new();
    let (mut rounds, mut steps) = (0, 0);
    let mut plays = Vec::new();
    let mut sparse = SparseInput::default();
    for path in std::env::args().skip(1) {
        let raw = std::fs::read(&path).unwrap();
        let mut r = Reader(&raw);
        while !r.0.is_empty() {
            let hands = [r.u64(), r.u64(), r.u64(), r.u64()];
            let scores = [r.u32() as i32, r.u32() as i32];
            let mut round = Round::new(Game::at_schupfen(hands, scores, r.u8()));
            rounds += 1;
            let mut broken = false;
            loop {
                match r.u8() {
                    0 => break,
                    1 => round.game.public.tichu |= 1 << r.u8(),
                    _ => {
                        let (actor, in_window) = (r.u8(), r.u8() == 1);
                        let crc = [r.u32(), r.u32(), r.u32()];
                        let action = decode(r.take(14), actor);
                        let (after, done) = (r.u32(), r.u8() == 1);
                        if broken {
                            continue;
                        }
                        steps += 1;
                        let mut fail = |what| {
                            let n = bad.entry(what).or_default();
                            *n += 1;
                            if *n <= 3 {
                                println!("{what} differs: {path} round {rounds} step {steps}: seat {actor} {action:?}");
                            }
                        };
                        if round.next_actor() != (actor, in_window) {
                            fail("seat asked");
                            broken = true;
                            continue;
                        }
                        let v = round.game.view(actor);
                        let pending = v.public.pending;
                        let mut legal: Vec<Vec<u8>> = Vec::new();
                        let mut mask = vec![0u8; PLAY_ACTIONS];
                        match pending {
                            Pending::None => {
                                let window = v.public.is_bomb_window_seat(actor);
                                let pass = v.legal_plays(&mut plays);
                                for c in &plays {
                                    let i = play_index(c);
                                    if let Some(i) = i {
                                        mask[i as usize] = 1;
                                    }
                                    let cost = if window { (0, 0) } else { resolution_cost(v.hand, c.cards) };
                                    let mut b = combo_bytes(c, window).to_vec();
                                    b.extend(i.map_or(-1, |i| i as i16).to_le_bytes());
                                    b.extend([cost.0 as u8, cost.1 as u8]);
                                    legal.push(b);
                                }
                                if pass {
                                    let mut b = plain(8, [0; 3]).to_vec();
                                    b.extend((PASS_INDEX as i16).to_le_bytes());
                                    b.extend([0, 0]);
                                    legal.push(b);
                                    if !window {
                                        mask[PASS_INDEX as usize] = 1;
                                    }
                                }
                            }
                            Pending::Wish(_) => {
                                legal.push(plain(9, [0; 3]).to_vec());
                                legal.extend((2..=14).map(|k| plain(9, [k, 0, 0]).to_vec()));
                            }
                            Pending::Dragon { winner, .. } => {
                                legal.extend([1, 3].map(|o| plain(10, [(winner + o) % 4, 0, 0]).to_vec()));
                            }
                            Pending::Schupfen(_) => {}
                        }
                        legal.sort();
                        if crc32fast::hash(&legal.concat()) != crc[0] {
                            fail("legal actions");
                        }
                        featurize(&v, v.public.current, &mut sparse);
                        let mut dense = vec![0f32; FEATURES];
                        for (i, x) in sparse.index.iter().zip(&sparse.value) {
                            dense[*i as usize] += x;
                        }
                        let dense: Vec<u8> = dense.iter().flat_map(|x| x.to_le_bytes()).collect();
                        if crc32fast::hash(&dense) != crc[1] {
                            fail("features");
                        }
                        if pending == Pending::None && crc32fast::hash(&mask) != crc[2] {
                            fail("mask");
                        }
                        let over = round.apply(action);
                        if over != done || crc32fast::hash(&state_bytes(&round.game)) != after {
                            fail("next state");
                            broken = true;
                        }
                    }
                }
            }
        }
    }
    println!("{rounds} rounds, {steps} steps, differences: {bad:?}");
    std::process::exit(!bad.is_empty() as i32);
}
