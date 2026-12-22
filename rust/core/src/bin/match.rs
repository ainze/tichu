//! Grandmaster against Master: full rounds, every deal played twice with the teams
//! swapped.
//!
//!     match --weights FILE --deals 1000 [--threads 8] [--seed 0]
//!           [--stages 4,8,16] [--b-stages 4,8,16] [--full-net] [--b-full-net]
//!
//!           [--pools 256,2048] [--ranges NET] [--start 0] [--out FILE]
//!
//!           [--b-ranges NET] [--endgame] [--b-endgame]
//!
//! --b-stages gives the other team a search too, to compare two settings. --pools lets
//! the first team search in weighted deals, one step per pool; --ranges in deals
//! made by a ranges net; --endgame lets it use the Endgame Solver. --out appends a line per
//! deal; --start skips the deals of an earlier run.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use std::io::Write;
use tichu_core::belief::{search_weighted, Logged};
use tichu_core::bot::Nets;
use tichu_core::cards::Cards;
use tichu_core::endgame::Solver;
use tichu_core::engine::{Game, Pending, Public};
use tichu_core::net::Weights;
use tichu_core::ranges::RangesNet;
use tichu_core::search::{grandmaster, is_considered, is_searched, sample_world, search, Config, Rng};

const MASTER: usize = 9;

#[derive(Default)]
struct Tally {
    /// Per deal: team A's points minus team B's, the mean of both seatings.
    deals: Vec<f64>,
    search_ms: Vec<f64>,
    changed: usize,
    /// Weighted searches that uniform deals would have answered differently.
    differs: usize,
    /// Per Decision given to the Endgame Solver: time, positions, whether it finished.
    solves: Vec<(f64, u64, bool)>,
}

/// A team's search, and its pools of weighted deals (none: uniform deals).
struct Bot {
    cfg: Config,
    pools: Vec<usize>,
    ranges: Option<RangesNet>,
    endgame: bool,
}

/// Points of team 0 minus team 1. `bots[team]` is that team's search, if any.
fn play_round(nets: &Nets, bots: [Option<&Bot>; 2], deck: &[u8], seed: u64, t: &mut Tally) -> f64 {
    let set = |cards: &[u8]| cards.iter().fold(0, |m: Cards, c| m | 1 << c);
    let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
    let mut grand = 0;
    for s in 0..4u8 {
        let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
        public.grand = grand;
        let hands = dealt.map(|d| set(&d[..8]));
        let state = Game { hands, public, received: [[tichu_core::cards::NO_CARD; 3]; 4] };
        grand |= (nets.calls_grand(&state.view(s), MASTER) as u8) << s;
    }
    let mut table = Logged::new(Game::at_schupfen(dealt.map(set), [0, 0], grand));
    let mut step = 0;
    let mut solver = Solver::default();
    loop {
        let (actor, _) = table.round.next_actor();
        let v = table.round.game.view(actor);
        let mut ranked = Vec::new();
        let mut action = nets.act(&v, MASTER, Some(&mut ranked)).expect("a legal move");
        if let Some(Bot { cfg, pools, ranges, endgame }) = bots[actor as usize % 2] {
            if is_searched(&v) || *endgame && is_considered(&v) {
                let start = Instant::now();
                let uniform = || search(nets, cfg, &v, &ranked, seed ^ step, None).unwrap();
                let special = !pools.is_empty() || ranges.is_some();
                let best = if pools.is_empty() {
                    let mut ask = |deal: &mut dyn FnMut(&mut Rng) -> Game| {
                        let solver = endgame.then_some(&mut solver);
                        grandmaster(nets, cfg, &v, action, &ranked, seed ^ step, None, deal, solver).unwrap()
                    };
                    let answer = match ranges {
                        Some(net) => ask(&mut net.dealer(&v)),
                        None => ask(&mut |rng| sample_world(&v, rng)),
                    };
                    if let Some(solved) = answer.solved {
                        t.solves.push((start.elapsed().as_secs_f64() * 1e3, solver.work().0, solved));
                    }
                    answer.action
                } else {
                    search_weighted(nets, cfg, pools, &v, &ranked, &table.log, seed ^ step)
                };
                if bots.iter().flatten().all(|b| b.pools.is_empty() && b.ranges.is_none()) || special {
                    t.search_ms.push(start.elapsed().as_secs_f64() * 1e3);
                    t.changed += (best != action) as usize;
                }
                // Not between two teams with ranges: it would double the time.
                if special && !bots.iter().all(|b| b.is_some_and(|b| b.ranges.is_some())) {
                    t.differs += (best != uniform()) as usize;
                }
                action = best;
            }
        }
        step += 1;
        if table.play(action, |v| nets.calls_tichu(v, MASTER)) {
            let s = table.round.game.public.scores;
            return (s[0] - s[1]) as f64;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: usize| get(name).map_or(default, |s| s.parse().expect("a number"));
    let nets = Nets::load(&Weights::load(get("--weights").expect("--weights").as_ref()).unwrap()).unwrap();
    let config = |name: &str, full: &str| {
        get(name).map(|s| Config {
            stages: s.split(',').map(|n| n.parse().expect("a number")).collect(),
            compressed: !args.iter().any(|a| a == full),
            ..Config::default()
        })
    };
    let pools = get("--pools").map_or(vec![], |s| s.split(',').map(|n| n.parse().expect("a number")).collect());
    let ranges = |name: &str| get(name).map(|p| RangesNet::load(&Weights::load(p.as_ref()).unwrap()).unwrap());
    let has = |name: &str| args.iter().any(|a| a == name);
    let a = Bot { cfg: config("--stages", "--full-net").unwrap_or_default(), pools, ranges: ranges("--ranges"), endgame: has("--endgame") };
    let b = config("--b-stages", "--b-full-net").map(|cfg| Bot {
        cfg, pools: vec![], ranges: ranges("--b-ranges"), endgame: has("--b-endgame"),
    });
    let file = get("--out").map(|p| Mutex::new(std::fs::File::options().create(true).append(true).open(p).unwrap()));
    let (n, seed) = (num("--deals", 1000), num("--seed", 0) as u64);
    let next = AtomicUsize::new(num("--start", 0));
    let total = Mutex::new(Tally::default());
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..num("--threads", 8) {
            s.spawn(|| loop {
                let deal = next.fetch_add(1, Ordering::Relaxed);
                if deal >= n {
                    break;
                }
                let mut rng = Rng((seed << 32) + deal as u64);
                let mut deck: Vec<u8> = (0..56).collect();
                rng.shuffle(&mut deck);
                let seed = rng.next();
                let mut t = Tally::default();
                let first = play_round(&nets, [Some(&a), b.as_ref()], &deck, seed, &mut t);
                let second = play_round(&nets, [b.as_ref(), Some(&a)], &deck, seed, &mut t);
                if let Some(f) = &file {
                    let line = format!(
                        "{{\"deal\":{deal},\"a\":{first},\"b\":{second},\"searched\":{},\"changed\":{},\"differs\":{},\"secs\":{:.1}}}\n",
                        t.search_ms.len(), t.changed, t.differs, t.search_ms.iter().sum::<f64>() / 1e3);
                    f.lock().unwrap().write_all(line.as_bytes()).unwrap();
                }
                let mut all = total.lock().unwrap();
                all.deals.push((first - second) / 2.0);
                all.search_ms.append(&mut t.search_ms);
                all.changed += t.changed;
                all.differs += t.differs;
                all.solves.append(&mut t.solves);
                if all.deals.len() % 250 == 0 {
                    report(&all, start);
                }
            });
        }
    });
    report(&total.lock().unwrap(), start);
}

fn report(t: &Tally, start: Instant) {
    let n = t.deals.len() as f64;
    let mean = t.deals.iter().sum::<f64>() / n;
    let var = t.deals.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let half = 1.96 * (var / n).sqrt();
    let mut ms = t.search_ms.clone();
    ms.sort_by(f64::total_cmp);
    println!(
        "{n} deals: {mean:+.2} points a round [{:+.2}, {:+.2}], {:.1}% of {} searched moves changed ({:.1}% not as in uniform deals), \
         search mean {:.0} p95 {:.0} ms, {:.0} s",
        mean - half, mean + half,
        100.0 * t.changed as f64 / ms.len() as f64, ms.len(), 100.0 * t.differs as f64 / ms.len() as f64,
        ms.iter().sum::<f64>() / ms.len() as f64, ms[(ms.len() as f64 * 0.95) as usize],
        start.elapsed().as_secs_f64()
    );
    if !t.solves.is_empty() {
        let mut ms: Vec<f64> = t.solves.iter().map(|s| s.0).collect();
        ms.sort_by(f64::total_cmp);
        println!(
            "  endgame: {} Decisions, {:.2}% solved, mean {:.1} p99 {:.0} max {:.0} ms, at most {} positions",
            ms.len(), 100.0 * t.solves.iter().filter(|s| s.2).count() as f64 / ms.len() as f64,
            ms.iter().sum::<f64>() / ms.len() as f64, ms[ms.len() * 99 / 100], ms[ms.len() - 1],
            t.solves.iter().map(|s| s.1).max().unwrap()
        );
    }
}
