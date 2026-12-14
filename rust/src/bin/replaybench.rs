//! Time the Rust rules and net input, and with weights the CPU nets, on recorded Rounds.
//! The Python side is `scripts/profiling/replay_bench.py`.
//!
//!     replaybench t.bin [w.safetensors]
use std::{hint::black_box, time::Instant};
use tichu_service::{actions::*, bot::Question, cards::*, engine::*, features::featurize, net::*};
const KINDS: [Kind; 8] = [
    Kind::Single,
    Kind::Pair,
    Kind::Triple,
    Kind::FullHouse,
    Kind::PairStep,
    Kind::Straight,
    Kind::FourBomb,
    Kind::StraightFlush,
];
struct R<'a>(&'a [u8]);
impl<'a> R<'a> {
    fn t(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn u8(&mut self) -> u8 {
        self.t(1)[0]
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.t(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.t(8).try_into().unwrap())
    }
}
enum Rec {
    Call(u8),
    Step(u8, Action),
}
fn dec(b: &[u8], seat: u8) -> Action {
    match b[0] {
        8 => Action::Pass,
        9 => Action::Wish(b[1]),
        10 => Action::Dragon(b[1]),
        11 => Action::Schupfen([b[1], b[2], b[3]]),
        k => {
            let c = Combo {
                kind: KINDS[k as usize],
                rank: b[1],
                len: b[2],
                aux: b[3],
                cards: u64::from_le_bytes(b[6..14].try_into().unwrap()),
            };
            if b[4] == 1 {
                Action::Bomb(seat, c)
            } else {
                Action::Play(c)
            }
        }
    }
}
fn main() {
    let raw = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut r = R(&raw);
    let mut rounds = vec![];
    while !r.0.is_empty() {
        let h = [r.u64(), r.u64(), r.u64(), r.u64()];
        let s = [r.u32() as i32, r.u32() as i32];
        let g = r.u8();
        let mut v = vec![];
        loop {
            match r.u8() {
                0 => break,
                1 => v.push(Rec::Call(r.u8())),
                _ => {
                    let a = r.u8();
                    r.u8();
                    r.t(12);
                    let x = dec(r.t(14), a);
                    r.t(5);
                    v.push(Rec::Step(a, x))
                }
            }
        }
        rounds.push((h, s, g, v));
    }
    let reps = 200;
    let t = Instant::now();
    let mut n = 0u64;
    let mut plays = Vec::new();
    let mut sp = SparseInput::default();
    let mut dense = vec![0f32; 965];
    for _ in 0..reps {
        for (h, s, g, v) in &rounds {
            let mut rd = Round::new(Game::at_schupfen(*h, *s, *g));
            for x in v {
                match x {
                    Rec::Call(s) => rd.game.public.tichu |= 1 << s,
                    Rec::Step(a, act) => {
                        n += 1;
                        let vw = rd.game.view(*a);
                        if vw.public.pending == Pending::None {
                            vw.legal_plays(&mut plays);
                            for c in &plays {
                                black_box(play_index(c));
                                black_box(resolution_cost(vw.hand, c.cards));
                            }
                        }
                        featurize(&vw, vw.public.current, &mut sp);
                        dense.fill(0.0);
                        for (i, x) in sp.index.iter().zip(&sp.value) {
                            dense[*i as usize] += x;
                        }
                        black_box(&dense);
                        rd.apply(*act);
                    }
                }
            }
        }
    }
    let e = t.elapsed().as_secs_f64();
    println!(
        "{} rounds x{reps}, {n} steps, {:.3} s, {:.3} us/step, {:.4} ms/round",
        rounds.len(),
        e,
        1e6 * e / n as f64,
        1e3 * e / (rounds.len() * reps) as f64
    );
    let Some(path) = std::env::args().nth(2) else {
        return;
    };
    let w = Weights::load(path.as_ref()).unwrap();
    let full = Policy::load(&w, false).unwrap();
    let fast = Policy::compressed(&w, &full).unwrap();
    let mut qs = vec![];
    for (h, s, g, v) in &rounds {
        let mut rd = Round::new(Game::at_schupfen(*h, *s, *g));
        for x in v {
            match x {
                Rec::Call(s) => rd.game.public.tichu |= 1 << s,
                Rec::Step(a, act) => {
                    {
                        let vw = rd.game.view(*a);
                        if !matches!(vw.public.pending, Pending::Schupfen(_)) {
                            let mut q = Question::default();
                            if q.ask(&vw).is_none() {
                                qs.push(q);
                            }
                        }
                    }
                    rd.apply(*act);
                }
            }
        }
    }
    println!(
        "{} net decisions a round",
        qs.len() as f64 / rounds.len() as f64
    );
    let (mut o, mut sc) = (vec![], Scratch::default());
    for (n, net) in [("full", &full), ("int8", &fast)] {
        for b in [1usize, 8, 32, 128, 512] {
            let t = Instant::now();
            let mut k = 0;
            for c in qs.chunks_exact(b) {
                if k > 6000 {
                    break;
                }
                k += b;
                let r: Vec<_> = c.iter().map(|q| q.query()).collect();
                net.logits(&r, 9, &mut o, &mut sc);
            }
            println!(
                "{n} batch {b}: {:.0} us/row",
                t.elapsed().as_secs_f64() * 1e6 / k as f64
            );
        }
    }
}
