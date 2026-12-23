//! Two play nets against each other (exploration, 2026-12-17): every deal played twice
//! with the teams swapped. Team A's on-turn plays come from --a-weights, everything else
//! (calls, Schupfen, wish, Dragon, Bomb Windows) from --weights, as do all of team B's.
//!
//!     duel --weights BASE --a-weights NEW --deals N [--seed S] [--threads 4]
//!          [--search --ranges R] [--out FILE]
//!
//! --search: both teams search their on-turn plays as Grandmaster does (stages
//! 4,8,16,32,64, deals of the ranges net); team A plays its deals out with NEW.
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tichu_service::belief::Logged;
use tichu_service::bot::Nets;
use tichu_service::cards::*;
use tichu_service::engine::*;
use tichu_service::net::Weights;
use tichu_service::ranges::RangesNet;
use tichu_service::search::*;

const MASTER: usize = 9;

fn set(cards: &[u8]) -> Cards {
    cards.iter().fold(0, |m, c| m | 1 << c)
}

/// Points of team 0 minus team 1; `a_team` plays with `new` on turn. Counts on-turn
/// moves of team A and how many differ from the base net's.
fn play_round(
    base: &Nets, new: &Nets, a_team: usize, search_with: Option<&RangesNet>, deck: &[u8], seed: u64,
    t: &mut (usize, usize),
) -> f64 {
    let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
    let mut grand = 0;
    for s in 0..4u8 {
        let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
        public.grand = grand;
        let st = Game { hands: dealt.map(|d| set(&d[..8])), public, received: [[NO_CARD; 3]; 4] };
        grand |= (base.calls_grand(&st.view(s), MASTER) as u8) << s;
    }
    let mut table = Logged::new(Game::at_schupfen(dealt.map(set), [0, 0], grand));
    let cfg = Config::default();
    let mut step = 0u64;
    loop {
        let (actor, in_window) = table.round.next_actor();
        let v = table.round.game.view(actor);
        let on_turn = !in_window && v.public.pending == Pending::None && !v.public.is_bomb_window_seat(actor);
        let mine = actor as usize % 2 == a_team;
        let nets = if mine && on_turn { new } else { base };
        let mut ranked = Vec::new();
        let mut action = nets.act(&v, MASTER, Some(&mut ranked)).expect("a legal move");
        if mine && on_turn && is_searched(&v) {
            t.0 += 1;
            t.1 += (action != base.act(&v, MASTER, None).unwrap()) as usize;
        }
        if let Some(r) = search_with {
            if on_turn && is_searched(&v) {
                action = search_in(nets, &cfg, &v, &ranked, seed ^ step, None, &mut r.dealer(&v)).unwrap();
            }
        }
        step += 1;
        if table.play(action, |v| base.calls_tichu(v, MASTER)) {
            let s = table.round.game.public.scores;
            return (s[0] - s[1]) as f64;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, d: usize| get(name).map_or(d, |s| s.parse().expect("a number"));
    let load = |p: String| Nets::load(&Weights::load(p.as_ref()).unwrap()).unwrap();
    let base = load(get("--weights").expect("--weights"));
    let new = load(get("--a-weights").expect("--a-weights"));
    let ranges = if args.iter().any(|a| a == "--search") {
        Some(RangesNet::load(&Weights::load(get("--ranges").expect("--ranges").as_ref()).unwrap()).unwrap())
    } else {
        None
    };
    let (n, seed) = (num("--deals", 1000), num("--seed", 0) as u64);
    let file = get("--out").map(|p| Mutex::new(std::fs::File::create(p).unwrap()));
    let next = AtomicUsize::new(0);
    let total = Mutex::new((Vec::new(), 0usize, 0usize));
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..num("--threads", 4) {
            s.spawn(|| loop {
                let deal = next.fetch_add(1, Ordering::Relaxed);
                if deal >= n {
                    break;
                }
                let mut rng = Rng((seed << 32) + deal as u64);
                let mut deck: Vec<u8> = (0..56).collect();
                rng.shuffle(&mut deck);
                let seed = rng.next();
                let mut t = (0, 0);
                // Team A sits as team 0, then as team 1.
                let first = play_round(&base, &new, 0, ranges.as_ref(), &deck, seed, &mut t);
                let second = play_round(&base, &new, 1, ranges.as_ref(), &deck, seed, &mut t);
                let d = (first - second) / 2.0;
                if let Some(f) = &file {
                    let line = format!("{{\"deal\":{deal},\"a0\":{first},\"a1\":{second},\"moves\":{},\"changed\":{}}}\n", t.0, t.1);
                    f.lock().unwrap().write_all(line.as_bytes()).unwrap();
                }
                let mut all = total.lock().unwrap();
                all.0.push(d);
                all.1 += t.0;
                all.2 += t.1;
                if all.0.len() % 1000 == 0 {
                    report(&all, start);
                }
            });
        }
    });
    report(&total.lock().unwrap(), start);
}

fn report(t: &(Vec<f64>, usize, usize), start: Instant) {
    let n = t.0.len() as f64;
    let mean = t.0.iter().sum::<f64>() / n;
    let var = t.0.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let half = 1.96 * (var / n).sqrt();
    let nonzero = t.0.iter().filter(|d| **d != 0.0).count();
    println!(
        "{{\"deals\":{n},\"mean\":{mean:.3},\"lo\":{:.3},\"hi\":{:.3},\"nonzero_deals\":{nonzero},\"a_moves\":{},\"a_changed\":{},\"secs\":{:.0}}}",
        mean - half, mean + half, t.1, t.2, start.elapsed().as_secs_f64()
    );
}
