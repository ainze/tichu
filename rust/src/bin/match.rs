//! Grandmaster against Master: full rounds, every deal played twice with the teams
//! swapped.
//!
//!     match --weights FILE --deals 1000 [--threads 8] [--seed 0]
//!           [--stages 4,8,16] [--b-stages 4,8,16] [--full-net] [--alternatives 2]
//!
//! --b-stages gives the other team a search too, to compare two sizes.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tichu_service::bot::Nets;
use tichu_service::cards::Cards;
use tichu_service::engine::{Action, Game, Pending, Public, Round};
use tichu_service::net::Weights;
use tichu_service::search::{is_searched, search, Config, Rng};

const MASTER: usize = 9;

#[derive(Default)]
struct Tally {
    /// Per deal: team A's points minus team B's, the mean of both seatings.
    deals: Vec<f64>,
    search_ms: Vec<f64>,
    changed: usize,
}

/// Points of team 0 minus team 1. `bots[team]` is that team's search, if any.
fn play_round(nets: &Nets, bots: [Option<&Config>; 2], deck: &[u8], seed: u64, t: &mut Tally) -> f64 {
    let set = |cards: &[u8]| cards.iter().fold(0, |m: Cards, c| m | 1 << c);
    let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
    let mut grand = 0;
    for s in 0..4u8 {
        let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
        public.grand = grand;
        let hands = dealt.map(|d| set(&d[..8]));
        let state = Game { hands, public, received: [[tichu_service::cards::NO_CARD; 3]; 4] };
        grand |= (nets.calls_grand(&state.view(s), MASTER) as u8) << s;
    }
    let mut round = Round::new(Game::at_schupfen(dealt.map(set), [0, 0], grand));
    let mut asked = grand;
    let mut step = 0;
    loop {
        let (actor, _) = round.next_actor();
        let v = round.game.view(actor);
        let mut ranked = Vec::new();
        let mut action = nets.act(&v, MASTER, Some(&mut ranked)).expect("a legal move");
        if let Some(cfg) = bots[actor as usize % 2] {
            if is_searched(&v) {
                let start = Instant::now();
                let best = search(nets, cfg, &v, &ranked, seed ^ step, None).unwrap();
                t.search_ms.push(start.elapsed().as_secs_f64() * 1e3);
                t.changed += (best != action) as usize;
                action = best;
            }
        }
        step += 1;
        if v.public.pending == Pending::None && action != Action::Pass && asked >> actor & 1 == 0 {
            asked |= 1 << actor;
            if nets.calls_tichu(&v, MASTER) {
                round.game.public.tichu |= 1 << actor;
            }
        }
        if round.apply(action) {
            let s = round.game.public.scores;
            return (s[0] - s[1]) as f64;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: usize| get(name).map_or(default, |s| s.parse().expect("a number"));
    let nets = Nets::load(&Weights::load(get("--weights").expect("--weights").as_ref()).unwrap()).unwrap();
    let config = |name: &str| {
        get(name).map(|s| Config {
            stages: s.split(',').map(|n| n.parse().expect("a number")).collect(),
            compressed: !args.iter().any(|a| a == "--full-net"),
            alternatives: num("--alternatives", 2),
            ..Config::default()
        })
    };
    let a = config("--stages").unwrap_or_default();
    let b = config("--b-stages");
    let (n, seed) = (num("--deals", 1000), num("--seed", 0) as u64);
    let next = AtomicUsize::new(0);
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
                let mut all = total.lock().unwrap();
                all.deals.push((first - second) / 2.0);
                all.search_ms.append(&mut t.search_ms);
                all.changed += t.changed;
                if all.deals.len() % 500 == 0 {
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
        "{n} deals: {mean:+.2} points a round [{:+.2}, {:+.2}], {:.1}% of {} searched moves changed, \
         search mean {:.0} p95 {:.0} ms, {:.0} s",
        mean - half, mean + half,
        100.0 * t.changed as f64 / ms.len() as f64, ms.len(),
        ms.iter().sum::<f64>() / ms.len() as f64, ms[(ms.len() as f64 * 0.95) as usize],
        start.elapsed().as_secs_f64()
    );
}
