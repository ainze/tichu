//! What an exact solver would add once few seats are left (throwaway measurement).
//!
//!     endgame_test two   --weights W --bc BC --deals N [--threads 4] [--seed S] [--out F]
//!     endgame_test three --weights W --ranges R --deals N [--worlds 30] ...
//!
//! Master self-play gives the endings. `two`: every ending is finished by each pair of
//! players from {solver, solver with arbitrary ties, Grandmaster, human-imitation net}.
//! `three`: solve with all hands open, and ask whether one move is best in every deal.
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tichu_core::belief::Logged;
use tichu_core::bot::Nets;
use tichu_core::cards::{Cards, NO_CARD};
use tichu_core::endgame::{diff, moves, same, Solver};
use tichu_core::engine::{Action, Game, Pending, Public, Round};
use tichu_core::net::Weights;
use tichu_core::ranges::RangesNet;
use tichu_core::search::{is_searched, search, search_in, Config, Rng};

const MASTER: usize = 9;

#[derive(Clone, Copy, PartialEq)]
enum Who {
    Exact,
    Arbitrary,
    /// The solver, keeping Grandmaster's move whenever it is exactly best.
    Tied,
    /// Grandmaster, and the solver once two seats are left.
    Late,
    /// Late, and with three seats left a move that is best in every imagined deal.
    Agree,
    Grandmaster,
    Master,
    Human,
}

struct Env {
    nets: Nets,
    bc: Option<Nets>,
    ranges: Option<RangesNet>,
}

fn start(nets: &Nets, deck: &[u8]) -> Logged {
    let set = |cards: &[u8]| cards.iter().fold(0, |m: Cards, c| m | 1 << c);
    let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
    let mut grand = 0;
    for s in 0..4u8 {
        let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
        public.grand = grand;
        let state = Game { hands: dealt.map(|d| set(&d[..8])), public, received: [[NO_CARD; 3]; 4] };
        grand |= (nets.calls_grand(&state.view(s), MASTER) as u8) << s;
    }
    Logged::new(Game::at_schupfen(dealt.map(set), [0, 0], grand))
}

/// Master self-play until at most `left` seats hold cards; None if the round ends first.
fn ending(nets: &Nets, deck: &[u8], left: usize) -> Option<Round> {
    let mut t = start(nets, deck);
    loop {
        let (actor, _) = t.round.next_actor();
        let a = nets.act(&t.round.game.view(actor), MASTER, None).unwrap();
        if t.play(a, |v| nets.calls_tichu(v, MASTER)) {
            return None;
        }
        if t.round.game.hands.iter().filter(|h| **h != 0).count() <= left {
            return Some(t.round);
        }
    }
}

fn bot(env: &Env, r: &Round, who: Who, seed: u64) -> Action {
    let v = r.game.view(r.next_actor().0);
    let nets = if who == Who::Human { env.bc.as_ref().expect("--bc") } else { &env.nets };
    let mut ranked = Vec::new();
    let a = nets.act(&v, MASTER, Some(&mut ranked)).unwrap();
    if who != Who::Grandmaster || !is_searched(&v) {
        return a;
    }
    let two = r.game.hands.iter().filter(|h| **h != 0).count() == 2;
    if two {
        // One deal is possible, so four play-outs say what 64 do.
        let cfg = Config { stages: vec![4], ..Config::default() };
        return search(nets, &cfg, &v, &ranked, seed, None).unwrap();
    }
    let net = env.ranges.as_ref().expect("--ranges");
    let best = search_in(nets, &Config::default(), &v, &ranked, seed, None, &mut net.dealer(&v));
    best.unwrap()
}

/// An exactly best move; among equals the net's favourite, or just the first.
fn solved(env: &Env, s: &mut Solver, r: &Round, arbitrary: bool) -> Option<Action> {
    let seat = r.next_actor().0;
    let sign = if seat % 2 == 0 { 1 } else { -1 };
    let all = s.all(r)?;
    let top = all.iter().map(|x| x.1 * sign).max().unwrap();
    let best: Vec<Action> = all.iter().filter(|x| x.1 * sign == top).map(|x| x.0).collect();
    if arbitrary || best.len() == 1 {
        return Some(best[0]);
    }
    let mut ranked = Vec::new();
    let a = env.nets.act(&r.game.view(seat), MASTER, Some(&mut ranked)).unwrap();
    ranked.insert(0, a);
    Some(ranked.into_iter().find(|a| best.iter().any(|b| same(r, a, b))).unwrap_or(best[0]))
}

/// Points still to come when `who[team]` finish the round.
fn finish(env: &Env, s: &mut Solver, from: &Round, who: [Who; 2], seed: u64) -> Option<i32> {
    let mut r = from.clone();
    let mut step = 0;
    loop {
        let w = who[r.next_actor().0 as usize % 2];
        let options = moves(&r);
        let a = if options.len() == 1 {
            options[0]
        } else {
            match w {
                Who::Exact => solved(env, s, &r, false)?,
                Who::Arbitrary => solved(env, s, &r, true)?,
                Who::Tied => {
                    let a = bot(env, &r, Who::Grandmaster, seed ^ step);
                    let sign = if r.next_actor().0 % 2 == 0 { 1 } else { -1 };
                    let all = s.all(&r)?;
                    let top = all.iter().map(|x| x.1 * sign).max().unwrap();
                    if all.iter().any(|x| x.1 * sign == top && same(&r, &x.0, &a)) {
                        a
                    } else {
                        solved(env, s, &r, false)?
                    }
                }
                Who::Late | Who::Agree if r.game.hands.iter().filter(|h| **h != 0).count() == 2 => {
                    solved(env, s, &r, false)?
                }
                Who::Agree => {
                    let a = bot(env, &r, Who::Grandmaster, seed ^ step);
                    let kept = agreed(env, &r, seed ^ step);
                    if kept.is_empty() || kept.iter().any(|k| same(&r, k, &a)) {
                        a
                    } else {
                        kept[0]
                    }
                }
                Who::Late => bot(env, &r, Who::Grandmaster, seed ^ step),
                w => bot(env, &r, w, seed ^ step),
            }
        };
        step += 1;
        if r.apply(a) {
            return Some(diff(&r) - diff(from));
        }
    }
}

/// The moves that are best in each of 20 imagined deals, all hands open; none when a
/// deal is too large to solve.
fn agreed(env: &Env, r: &Round, seed: u64) -> Vec<Action> {
    let (seat, window) = r.next_actor();
    let v = r.game.view(seat);
    if window || !is_searched(&v) || sizes(r).iter().sum::<u32>() > 15 {
        return vec![];
    }
    let mut kept = moves(r);
    let sign = if seat % 2 == 0 { 1 } else { -1 };
    for d in env.ranges.as_ref().unwrap().deals(&v, 20, &mut Rng(seed ^ 77)) {
        let w = Round::new(d);
        let Some(all) = Solver::new(3_000_000).all(&w) else { return vec![] };
        let top = all.iter().map(|x| x.1 * sign).max().unwrap();
        kept.retain(|k| all.iter().any(|x| x.1 * sign == top && same(r, &x.0, k)));
        if kept.is_empty() {
            break;
        }
    }
    kept
}

fn sizes(r: &Round) -> Vec<u32> {
    r.game.hands.iter().map(|h| h.count_ones()).collect()
}

/// Regret of `who`'s move: [seat, leading, choices, how many are best, regret].
fn regret(env: &Env, s: &mut Solver, r: &Round, who: Who, seed: u64) -> Option<[i32; 5]> {
    let seat = r.next_actor().0;
    let all = s.all(r)?;
    let sign = if seat % 2 == 0 { 1 } else { -1 };
    let top = all.iter().map(|x| x.1 * sign).max().unwrap();
    let a = bot(env, r, who, seed);
    let mine = all.iter().find(|x| same(r, &x.0, &a)).expect("a listed move").1 * sign;
    let n = all.iter().filter(|x| x.1 * sign == top).count();
    let leading = r.game.public.trick.top.is_none();
    Some([seat as i32, leading as i32, all.len() as i32, n as i32, top - mine])
}

fn two(env: &Env, deck: &[u8], seed: u64, limit: u64) -> String {
    let Some(r) = ending(&env.nets, deck, 2) else { return "{\"ending\":0}".into() };
    let mut s = Solver::new(limit);
    let t = Instant::now();
    let value = s.value(&r);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let nodes = s.nodes;
    let head = format!(
        "{{\"ending\":1,\"sizes\":{:?},\"out\":{:?},\"actor\":{},\"trick\":{},\"solve_ms\":{ms:.2},\"nodes\":{nodes}",
        sizes(&r), r.game.public.out_order.get(), r.next_actor().0,
        r.game.public.trick.top.is_some());
    let Some(value) = value else { return format!("{head},\"solved\":0}}") };
    s.limit = u64::MAX;
    let mut out = format!("{head},\"solved\":1,\"value\":{value}");
    use Who::*;
    let t = Instant::now();
    let pairs = [
        ("ss", [Exact, Exact]), ("gg", [Grandmaster; 2]), ("sg", [Exact, Grandmaster]),
        ("gs", [Grandmaster, Exact]), ("ag", [Arbitrary, Grandmaster]), ("ga", [Grandmaster, Arbitrary]),
        ("tg", [Tied, Grandmaster]), ("gt", [Grandmaster, Tied]), ("th", [Tied, Human]), ("ht", [Human, Tied]),
        ("mm", [Master; 2]), ("sm", [Exact, Master]), ("ms", [Master, Exact]),
        ("gh", [Grandmaster, Human]), ("hg", [Human, Grandmaster]), ("sh", [Exact, Human]),
        ("hs", [Human, Exact]), ("ah", [Arbitrary, Human]), ("ha", [Human, Arbitrary]),
    ];
    for (name, who) in pairs {
        let v = finish(env, &mut s, &r, who, seed).unwrap();
        out += &format!(",\"{name}\":{v}");
    }
    // Every Grandmaster decision of the Grandmaster line.
    let mut x = r.clone();
    let mut rows = Vec::new();
    loop {
        let options = moves(&x);
        let a = if options.len() == 1 {
            options[0]
        } else {
            let g = regret(env, &mut s, &x, Grandmaster, seed).unwrap();
            rows.push(g.to_vec());
            bot(env, &x, Grandmaster, seed)
        };
        if x.apply(a) {
            break;
        }
    }
    out + &format!(",\"moves\":{rows:?},\"total_ms\":{:.1}}}", t.elapsed().as_secs_f64() * 1e3)
}

fn three(env: &Env, deck: &[u8], seed: u64, limit: u64, worlds: usize, max_cards: u32, forks: bool) -> String {
    let Some(mut r) = ending(&env.nets, deck, 3) else { return "{\"ending\":0}".into() };
    if r.game.hands.iter().filter(|h| **h != 0).count() != 3 {
        return "{\"ending\":0}".into();
    }
    let mut s = Solver::new(limit);
    let t = Instant::now();
    let value = s.value(&r);
    let mut out = format!(
        "{{\"ending\":1,\"sizes\":{:?},\"out\":{:?},\"solve_ms\":{:.2},\"nodes\":{},\"solved\":{}",
        sizes(&r), r.game.public.out_order.get(), t.elapsed().as_secs_f64() * 1e3, s.nodes,
        value.is_some() as u8);
    if forks {
        s.limit = u64::MAX;
        use Who::*;
        let gm = Grandmaster;
        let honest = [("gg", [gm, gm]), ("lg", [Late, gm]), ("gl", [gm, Late]), ("kg", [Agree, gm]), ("gk", [gm, Agree])];
        let open = [("sg", [Exact, gm]), ("gs", [gm, Exact])];
        let small = value.is_some() && s.nodes < 300_000;
        for (name, who) in honest.iter().chain(open.iter().filter(|_| small)) {
            out += &format!(",\"{name}\":{}", finish(env, &mut s, &r, *who, seed).unwrap());
        }
    }
    // Along the Grandmaster line while three are left: is one move best in every deal?
    let mut rows: Vec<String> = Vec::new();
    let mut rng = Rng(seed);
    while r.game.hands.iter().filter(|h| **h != 0).count() == 3 {
        let options = moves(&r);
        let mut a = options[0];
        if options.len() > 1 {
            a = bot(env, &r, Who::Grandmaster, seed);
            let (seat, window) = r.next_actor();
            if worlds > 0 && sizes(&r).iter().sum::<u32>() <= max_cards && !window && is_searched(&r.game.view(seat)) {
                let v = r.game.view(seat);
                let deals = env.ranges.as_ref().unwrap().deals(&v, worlds, &mut rng);
                let sign = if seat % 2 == 0 { 1 } else { -1 };
                let mut kept: Vec<Action> = options.clone();
                let (mut done, mut lost) = (0, 0);
                let mut sum = vec![0i64; options.len()];
                for d in &deals {
                    let w = Round::new(d.clone());
                    let mut s = Solver::new(limit);
                    let Some(all) = s.all(&w) else { continue };
                    done += 1;
                    let top = all.iter().map(|x| x.1 * sign).max().unwrap();
                    kept.retain(|k| all.iter().any(|x| x.1 * sign == top && same(&r, &x.0, k)));
                    for (i, o) in options.iter().enumerate() {
                        let mine = all.iter().find(|x| same(&r, &x.0, o)).unwrap().1 * sign;
                        sum[i] += mine as i64;
                        if same(&r, o, &a) {
                            lost += top - mine;
                        }
                    }
                }
                let played = kept.iter().any(|k| same(&r, k, &a)) as u8;
                let leading = r.game.public.trick.top.is_none() as u8;
                let g = options.iter().position(|o| same(&r, o, &a)).unwrap();
                let gap = *sum.iter().max().unwrap() - sum[g];
                let hidden: u32 = sizes(&r).iter().sum::<u32>() - v.hand.count_ones();
                rows.push(format!(
                    "[{seat},{leading},{},{},{played},{lost},{done},{gap},{hidden}]", options.len(), kept.len()));
            }
        }
        if r.apply(a) {
            break;
        }
    }
    out + &format!(",\"moves\":[{}],\"total_ms\":{:.0}}}", rows.join(","), t.elapsed().as_secs_f64() * 1e3)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let num = |n: &str, d: usize| get(n).map_or(d, |s| s.parse().expect("a number"));
    let load = |p: String| Weights::load(p.as_ref()).unwrap();
    let env = Env {
        nets: Nets::load(&load(get("--weights").expect("--weights"))).unwrap(),
        bc: get("--bc").map(|p| Nets::load(&load(p)).unwrap()),
        ranges: get("--ranges").map(|p| RangesNet::load(&load(p)).unwrap()),
    };
    let (n, seed, limit) = (num("--deals", 100), num("--seed", 0) as u64, num("--limit", 20_000_000) as u64);
    let worlds = num("--worlds", 0);
    let max_cards = num("--max-cards", 15) as u32;
    let forks = args.iter().any(|a| a == "--forks");
    let file = Mutex::new(std::fs::File::create(get("--out").expect("--out")).unwrap());
    let next = AtomicUsize::new(0);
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
                let line = match args[1].as_str() {
                    "two" => two(&env, &deck, seed, limit),
                    "three" => three(&env, &deck, seed, limit, worlds, max_cards, forks),
                    x => panic!("{x}?"),
                };
                writeln!(file.lock().unwrap(), "{line}").unwrap();
            });
        }
    });
}
