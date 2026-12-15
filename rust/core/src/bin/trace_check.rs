//! Replay rounds recorded by `parity/trace.py` and compare everything derived.
use std::collections::BTreeMap;
use tichu_core::actions::*;
use tichu_core::codec::*;
use tichu_core::cards::*;
use tichu_core::engine::*;
use tichu_core::features::{featurize, FEATURES};
use tichu_core::net::SparseInput;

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
