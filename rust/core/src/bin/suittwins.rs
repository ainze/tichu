//! How much of the wide Value Search goes to plays that differ only in suits.
//!
//!     suittwins WEIGHTS RANGES OUT.jsonl [rounds] [threads] [sample 1 in n] [seed]
//!
//! Master plays all seats. Every searched Decision is counted; one in n is searched
//! three ways in the same deals: as served, twins dropped, twins replaced by the next
//! distinct plays. Where the served and replaced picks differ, both are scored in
//! 1,000 fresh deals.
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tichu_core::actions::play_index;
use tichu_core::belief::Logged;
use tichu_core::bot::Nets;
use tichu_core::cards::*;
use tichu_core::endgame::is_solvable;
use tichu_core::engine::{Action, Game, Pending, Public, View};
use tichu_core::net::Weights;
use tichu_core::ranges::RangesNet;
use tichu_core::search::{is_searched, play_out, search_in, Config, Rng};

/// Cards of `hand` in a straight flush of 5 or more.
fn flush_cards(hand: Cards) -> Cards {
    let mut out = 0;
    for s in 0..4 {
        let suit = (hand >> (13 * s)) & 0x1fff;
        for start in 0..9 {
            let run = 0x1fu64 << start;
            if suit & run == run {
                out |= run << (13 * s);
            }
        }
    }
    out
}

type Key = (u8, u8, u8, u8, u64, Cards);

/// Equal for plays that the rules cannot tell apart from here on: the same
/// combination, leaving the same ranks and the same straight flushes.
fn key(v: &View, a: &Action) -> Key {
    match a {
        Action::Play(c) => {
            let rest = v.hand & !c.cards;
            let ranks = (2..=14).fold(rest >> 52, |k, r| k << 3 | of_rank(rest, r).count_ones() as u64);
            (c.kind as u8, c.rank, c.len, c.aux, ranks, flush_cards(rest))
        }
        _ => (255, 0, 0, 0, 0, 0),
    }
}

fn intent(a: &Action) -> Option<u16> {
    match a {
        Action::Play(c) => play_index(c),
        _ => None,
    }
}

fn distinct(v: &View, plays: &[Action]) -> Vec<Action> {
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for a in plays {
        let k = key(v, a);
        if !seen.contains(&k) {
            seen.push(k);
            out.push(*a);
        }
    }
    out
}

fn lead(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len() as f64;
    let mean = a.iter().zip(b).map(|(a, b)| a - b).sum::<f64>() / n;
    let square = a.iter().zip(b).map(|(a, b)| (a - b - mean).powi(2)).sum::<f64>();
    let se = (square / (n - 1.0)).sqrt() / n.sqrt();
    (mean, if se > 0.0 { mean / se } else { f64::INFINITY })
}

/// `search_in`, which also returns the live candidates at each stage.
fn counted(nets: &Nets, cfg: &Config, v: &View, candidates: &[Action], seed: u64,
           deal: &mut dyn FnMut(&mut Rng) -> Game) -> (Action, Vec<Vec<usize>>) {
    let mut rng = Rng(seed);
    let mut trace = Vec::new();
    let mut live: Vec<usize> = (0..candidates.len()).collect();
    let mut values = vec![Vec::new(); candidates.len()];
    let mut done = 0;
    if candidates.len() < 2 {
        return (candidates[0], trace);
    }
    let stages = if is_solvable(v) { &[1][..] } else { &cfg.stages };
    for (i, stage) in stages.iter().enumerate() {
        let worlds: Vec<Game> = (done..*stage).map(|_| deal(&mut rng)).collect();
        let moves: Vec<Action> = live.iter().map(|c| candidates[*c]).collect();
        trace.push(live.clone());
        let block = play_out(nets, cfg, v.seat, &moves, &worlds, None).unwrap();
        for (c, block) in live.iter().zip(block) {
            values[*c].extend(block);
        }
        done = *stage;
        if i + 1 < stages.len() {
            live.retain(|c| *c == 0 || lead(&values[*c], &values[0]).0 >= cfg.min_lead);
        }
        if live.len() == 1 {
            return (candidates[0], trace);
        }
    }
    let mut best = (0, f64::NEG_INFINITY);
    for c in live.into_iter().skip(1) {
        let (mean, t) = lead(&values[c], &values[0]);
        if mean >= cfg.min_lead && t >= cfg.min_t && mean > best.1 {
            best = (c, mean);
        }
    }
    (candidates[best.0], trace)
}

fn playouts(trace: &[Vec<usize>], stages: &[usize]) -> usize {
    let mut done = 0;
    trace.iter().zip(stages).map(|(l, s)| { let n = (s - done) * l.len(); done = *s; n }).sum()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: usize| args.get(i).map_or(d, |s| s.parse().unwrap());
    let nets = Nets::load(&Weights::load(args[1].as_ref()).unwrap()).unwrap();
    let ranges = RangesNet::load(&Weights::load(args[2].as_ref()).unwrap()).unwrap();
    let file = Mutex::new(std::fs::File::create(&args[3]).unwrap());
    let (rounds, threads, every, seed0) = (num(4, 20), num(5, 1), num(6, 10), num(7, 1) as u64);
    let cfg = Config::wide();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let r = next.fetch_add(1, Ordering::Relaxed);
                if r >= rounds {
                    break;
                }
                let mut rng = Rng((seed0 << 32) + r as u64);
                let mut deck: Vec<u8> = (0..56).collect();
                rng.shuffle(&mut deck);
                let set = |cards: &[u8]| cards.iter().fold(0, |m: Cards, c| m | 1 << c);
                let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
                let mut grand = 0;
                for s in 0..4u8 {
                    let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
                    public.grand = grand;
                    let state = Game { hands: dealt.map(|d| set(&d[..8])), public, received: [[NO_CARD; 3]; 4] };
                    grand |= (nets.calls_grand(&state.view(s), 9) as u8) << s;
                }
                let mut table = Logged::new(Game::at_schupfen(dealt.map(set), [0, 0], grand));
                loop {
                    let (actor, _) = table.round.next_actor();
                    let game = table.round.game.clone();
                    let v = game.view(actor);
                    let mut ranked = Vec::new();
                    let action = nets.act(&v, 9, Some(&mut ranked)).unwrap();
                    if is_searched(&v) {
                        let line = decision(&nets, &ranges, &cfg, &v, &ranked, &mut rng, every, r);
                        file.lock().unwrap().write_all(line.as_bytes()).unwrap();
                    }
                    if table.play(action, |v| nets.calls_tichu(v, 9)) {
                        break;
                    }
                }
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn decision(nets: &Nets, ranges: &RangesNet, cfg: &Config, v: &View, ranked: &[Action], rng: &mut Rng,
            every: usize, round: usize) -> String {
    let all = distinct(v, ranked);
    let top = &ranked[..ranked.len().min(cfg.alternatives + 1)];
    let dropped = distinct(v, top);
    let filled = &all[..all.len().min(cfg.alternatives + 1)];
    let four = &ranked[..ranked.len().min(4)];
    // Twins that share the policy's logit, against twins of a single with another logit.
    let mut same_logit = 0;
    let mut cost_differs = 0;
    for (i, a) in top.iter().enumerate() {
        if top[..i].iter().any(|b| key(v, a) == key(v, b)) {
            same_logit += top[..i].iter().any(|b| key(v, a) == key(v, b) && intent(a) == intent(b)) as usize;
        } else if intent(a).is_some() && top[..i].iter().any(|b| intent(a) == intent(b)) {
            cost_differs += 1; // one Intent, but it matters which cards: a bomb broken or not
        }
    }
    let mut out = format!(
        "{{\"round\":{round},\"hand\":{},\"lead\":{},\"solvable\":{},\"legal\":{},\"legal_distinct\":{},\"top\":{},\"top_distinct\":{},\"same_logit\":{same_logit},\"breaks_bomb\":{cost_differs},\"rev\":{},\"rev_distinct\":{}",
        v.hand.count_ones(), v.public.trick.top.is_none(), is_solvable(v), ranked.len(), all.len(),
        top.len(), dropped.len(), four.len(), distinct(v, four).len());
    if rng.below(every) == 0 {
        let seed = rng.next();
        let mut ms = [0.0; 3];
        let mut picks = [Action::Pass; 3];
        let mut traces = vec![Vec::new(); 3];
        let first = rng.below(3);
        for i in 0..3 {
            let arm = (first + i) % 3;
            let candidates = [top, &dropped, filled][arm];
            let start = Instant::now();
            // Making the dealer runs the ranges net, as in the service.
            let (pick, trace) = counted(nets, cfg, v, candidates, seed, &mut ranges.dealer(v));
            ms[arm] = start.elapsed().as_secs_f64() * 1e3;
            picks[arm] = pick;
            traces[arm] = trace;
        }
        if rng.below(20) == 0 {
            let real = search_in(nets, cfg, v, ranked, seed, None, &mut ranges.dealer(v)).unwrap();
            assert_eq!(real, picks[0], "the copy differs from the served search");
        }
        let live = |t: &Vec<Vec<usize>>| t.iter().map(Vec::len).collect::<Vec<_>>();
        let last_distinct = traces[0].last().map_or(0, |l| {
            distinct(v, &l.iter().map(|c| top[*c]).collect::<Vec<_>>()).len()
        });
        let k = picks.map(|p| key(v, &p));
        out += &format!(
            ",\"ms\":{ms:?},\"playouts\":{:?},\"live\":{:?},\"last_distinct\":{last_distinct},\"changed\":{},\"changed_to_twin\":{},\"drop_differs\":{},\"fill_differs\":{}",
            traces.iter().map(|t| if is_solvable(v) { t.iter().map(Vec::len).sum() } else { playouts(t, &cfg.stages) }).collect::<Vec<_>>(),
            traces.iter().map(live).collect::<Vec<_>>(),
            picks[0] != ranked[0], picks[0] != ranked[0] && k[0] == key(v, &ranked[0]),
            k[1] != k[0], k[2] != k[0]);
        // Fresh deals: is the pick with the slots refilled better than the served one?
        if k[2] != k[0] {
            let mut fresh = Rng(rng.next());
            let mut dealer = ranges.dealer(v);
            let worlds: Vec<Game> = (0..if is_solvable(v) { 1 } else { 1000 }).map(|_| dealer(&mut fresh)).collect();
            let value = play_out(nets, cfg, v.seat, &[picks[0], picks[2]], &worlds, None).unwrap();
            out += &format!(",\"fill_gain\":{}", lead(&value[1], &value[0]).0);
        }
    }
    out + "}\n"
}
