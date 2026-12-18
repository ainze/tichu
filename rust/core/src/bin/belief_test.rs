//! Tests of weighted deals (docs/notes/2026-12-14-belief-weighted-deals.md).
//!
//!     belief_test check   --weights W --deals N
//!     belief_test survive --weights W --deals N --per-deal K --worlds 256,1024,...
//!     belief_test reprice --weights W --tuned T --deals N --worlds N --share S
//!     belief_test ranges  --weights W --tuned T --deals N --worlds N --share S --sets 1,3,11 [--ranges NET]
//!     belief_test gen     --weights W --deals N --per-deal K --out FILE (writes FILE and FILE.feat)
//!     belief_test agree   --weights W --deals N --per-deal K
//!     belief_test rounds  --weights W --rounds FILE --per-deal K --worlds N
//!
//! Common: [--threads 8] [--seed 0] [--out FILE]. Every result is one line of JSON.
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tichu_core::belief::*;
use tichu_core::bot::Nets;
use tichu_core::cards::*;
use tichu_core::engine::*;
use tichu_core::features::featurize;
use tichu_core::ranges::{index, RangesNet};
use tichu_core::net::{SparseInput, Weights};
use tichu_core::search::*;

const MASTER: usize = 9;
const LEVELS: [f64; 3] = [1.0, 0.5, 0.25];

/// One seat's searched Decision in a finished round.
struct Moment {
    game: Game,
    seat: u8,
    /// Length of the log at that time.
    past: usize,
    action: Action,
}

fn set(cards: &[u8]) -> Cards {
    cards.iter().fold(0, |m, c| m | 1 << c)
}

/// A round played by the net, as `match` plays it: its log and searched Decisions.
fn play_round(nets: &Nets, rng: &mut Rng) -> (Vec<Event>, Vec<Moment>) {
    let mut deck: Vec<u8> = (0..56).collect();
    rng.shuffle(&mut deck);
    let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
    let mut grand = 0;
    for s in 0..4u8 {
        let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
        public.grand = grand;
        let state = Game { hands: dealt.map(|d| set(&d[..8])), public, received: [[NO_CARD; 3]; 4] };
        grand |= (nets.calls_grand(&state.view(s), MASTER) as u8) << s;
    }
    let start = Game::at_schupfen(dealt.map(set), [0, 0], grand);
    follow(start, |v| nets.act(v, MASTER, None).expect("a legal move"), |v| nets.calls_tichu(v, MASTER))
}

/// Play a round to its end, noting every on-turn play and pass.
fn follow(
    start: Game, mut act: impl FnMut(&View) -> Action, mut calls: impl FnMut(&View) -> bool,
) -> (Vec<Event>, Vec<Moment>) {
    let mut table = Logged::new(start);
    let mut moments = Vec::new();
    loop {
        let (actor, in_window) = table.round.next_actor();
        let game = &table.round.game;
        let v = game.view(actor);
        let action = act(&v);
        if !in_window && is_searched(&v) {
            moments.push(Moment { game: game.clone(), seat: actor, past: table.log.len(), action });
        }
        if table.play(action, &mut calls) {
            return (table.log, moments);
        }
    }
}

/// A recorded human round (written by the retired `parity/human_rounds.py`, tag `pre-phase-6`). None when the log does not fit
/// the rules here, as when a bomb came after a step the log leaves out.
fn read_round(line: &str) -> Option<(Vec<Event>, Vec<Moment>)> {
    let r: serde_json::Value = serde_json::from_str(line).unwrap();
    let int = |v: &serde_json::Value| v.as_i64().unwrap();
    let hands = [0, 1, 2, 3].map(|s| int(&r["hands"][s]) as Cards);
    let scores = [0, 1].map(|t| int(&r["scores"][t]) as i32);
    let mut start = Game::at_schupfen(hands, scores, int(&r["grand"]) as u8);
    start.public.tichu = int(&r["tichu"]) as u8;
    let mut round = Round::new(start);
    let mut played = 0u8;
    let (mut log, mut moments) = (Vec::new(), Vec::new());
    for step in r["steps"].as_array().unwrap() {
        let (seat, code) = (int(&step[0]) as u8, step[1].as_str().unwrap());
        if code == "T" {
            round.game.public.tichu |= 1 << seat;
            continue;
        }
        let action = decode(code, seat);
        let bomb = matches!(action, Action::Bomb(..));
        // The log does not say who declined a Bomb Window.
        while round.next_actor().1 && !(bomb && round.next_actor().0 == seat) {
            if round.apply(Action::Pass) {
                return None;
            }
        }
        if round.next_actor().0 != seat {
            return None;
        }
        let v = round.game.view(seat);
        let on_turn = v.public.pending == Pending::None && !bomb;
        if on_turn && !v.public.is_bomb_window_seat(seat) {
            if is_searched(&v) {
                moments.push(Moment { game: round.game.clone(), seat, past: log.len(), action });
            }
            let mut before = round.game.public.clone();
            let mut called = None;
            if action != Action::Pass && (played | before.grand) >> seat & 1 == 0 {
                // The bot answers the Tichu question with its move already chosen.
                called = Some(before.tichu >> seat & 1 == 1);
                before.tichu &= !(1 << seat);
            }
            log.push(Event { before, action, called });
        }
        if v.public.pending == Pending::None && action != Action::Pass {
            played |= 1 << seat;
        }
        if round.apply(action) {
            return Some((log, moments));
        }
    }
    None
}

/// The 14-byte action format (`codec.rs`), in hex.
fn decode(hex: &str, seat: u8) -> Action {
    const KINDS: [Kind; 8] = [
        Kind::Single, Kind::Pair, Kind::Triple, Kind::FullHouse,
        Kind::PairStep, Kind::Straight, Kind::FourBomb, Kind::StraightFlush,
    ];
    let b: Vec<u8> = (0..14).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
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

struct Args(Vec<String>);
impl Args {
    fn get(&self, name: &str) -> Option<String> {
        self.0.iter().position(|a| a == name).and_then(|i| self.0.get(i + 1)).cloned()
    }
    fn num(&self, name: &str, default: usize) -> usize {
        self.get(name).map_or(default, |s| s.parse().expect("a number"))
    }
    fn nets(&self, name: &str) -> Nets {
        Nets::load(&Weights::load(self.get(name).expect(name).as_ref()).unwrap()).unwrap()
    }
}

/// `log p(deal)` of the truth against uniform deals, and who holds each hidden card.
fn truth_scores(m: &Moment, worlds: &[Game], lw: &[Vec<f64>], truth: &[f64]) -> Vec<String> {
    let v = m.game.view(m.seat);
    let known = v.given.iter().filter(|c| **c != NO_CARD).fold(0, |a, c| a | 1u64 << c);
    let hidden: Vec<u8> = iter(ALL_CARDS & !v.hand & !m.game.public.played() & !known).collect();
    let holder = |g: &Game, c: u8| (0..4).find(|s| g.hands[*s] >> c & 1 == 1).unwrap();
    let count = |w: &dyn Fn(usize) -> f64, cards: &[u8]| -> f64 {
        let held = |c: u8| -> f64 {
            let t = holder(&m.game, c);
            (0..worlds.len()).filter(|i| worlds[*i].hands[t] >> c & 1 == 1).map(|i| w(i)).sum()
        };
        cards.iter().map(|c| held(*c)).sum::<f64>() / cards.len().max(1) as f64
    };
    let high: Vec<u8> = hidden.iter().copied()
        .filter(|c| *c == PHOENIX || *c == DRAGON || (*c < 52 && rank_of(*c) == 14)).collect();
    let n = worlds.len() as f64;
    let mut out = vec![format!("{:.5},{:.5}", count(&|_| 1.0 / n, &hidden), count(&|_| 1.0 / n, &high))];
    for k in 0..LEVELS.len() {
        let all: Vec<f64> = lw.iter().map(|l| l[k]).collect();
        let top = all.iter().copied().fold(truth[k], f64::max);
        let mean = all.iter().map(|l| (l - top).exp()).sum::<f64>() / n;
        let lift = (truth[k] - top) - mean.max(1e-300).ln();
        match normalise(all.iter().copied()) {
            Some(w) => out.push(format!("{:.4},{:.1},{:.5},{:.5}", lift.clamp(-99.0, 99.0), effective(&w),
                                        count(&|i| w[i], &hidden), count(&|i| w[i], &high))),
            None => out.push("99,0,0,0".into()),
        }
    }
    out.push(format!("{}", high.len()));
    out
}

fn main() {
    let args = Args(std::env::args().collect());
    let mode = args.0.get(1).cloned().unwrap_or_default();
    let nets = args.nets("--weights");
    let tuned = args.get("--tuned").map(|_| args.nets("--tuned"));
    let human: Option<Vec<String>> = args.get("--rounds")
        .map(|p| std::fs::read_to_string(p).unwrap().lines().map(String::from).collect());
    let n = human.as_ref().map_or(args.num("--deals", 100), |h| h.len());
    let seed = args.num("--seed", 0) as u64;
    let per_deal = args.num("--per-deal", 4);
    let counts: Vec<usize> = args.get("--worlds").unwrap_or("256".into())
        .split(',').map(|s| s.parse().unwrap()).collect();
    let draws = args.num("--draws", 4);
    let sets: Vec<usize> = args.get("--sets").unwrap_or("0,1,2,3,4".into())
        .split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let ranges_nets: Vec<RangesNet> = args.get("--ranges").map_or(vec![], |list| {
        list.split(',').map(|p| RangesNet::load(&Weights::load(p.as_ref()).unwrap()).unwrap()).collect()
    });
    let ranges_net = ranges_nets.first();
    let swaps = args.num("--swaps", 3000);
    let share = args.num("--share", 100) as u64;
    let next = AtomicUsize::new(0);
    let file = args.get("--out").map(|p| std::fs::File::create(p).unwrap());
    let out: Mutex<Box<dyn Write + Send>> = Mutex::new(match file {
        Some(f) => Box::new(std::io::BufWriter::new(f)),
        None => Box::new(std::io::stdout()),
    });
    std::thread::scope(|s| {
        for _ in 0..args.num("--threads", 8) {
            s.spawn(|| loop {
                let deal = next.fetch_add(1, Ordering::Relaxed);
                if deal >= n {
                    break;
                }
                let mut rng = Rng((seed << 32) + deal as u64);
                let (log, moments) = match &human {
                    None => play_round(&nets, &mut rng),
                    Some(rounds) => match read_round(&rounds[deal]) {
                        Some(r) => r,
                        None => {
                            eprintln!("round {deal} left out");
                            continue;
                        }
                    },
                };
                let mut lines = Vec::new();
                match mode.as_str() {
                    "check" => lines.push(check(&nets, &log, &moments)),
                    "survive" | "rounds" => {
                        for _ in 0..per_deal.min(moments.len()) {
                            let m = &moments[rng.below(moments.len())];
                            lines.push(format!("{{\"deal\":{deal},{}}}",
                                               survive(&nets, &log, m, &counts, &mut rng)));
                        }
                    }
                    "reprice" => {
                        let tuned = tuned.as_ref().expect("--tuned");
                        for m in &moments {
                            let v = m.game.view(m.seat);
                            let other = tuned.act(&v, MASTER, None).unwrap();
                            if other == m.action || rng.next() % 100 >= share {
                                continue;
                            }
                            lines.push(format!("{{\"deal\":{deal},{}}}",
                                reprice(&nets, &log, m, other, counts[0], draws, &mut rng)));
                        }
                    }
                    "ranges" => {
                        let tuned = tuned.as_ref().expect("--tuned");
                        for m in &moments {
                            let v = m.game.view(m.seat);
                            let other = tuned.act(&v, MASTER, None).unwrap();
                            if other == m.action || rng.next() % 100 >= share {
                                continue;
                            }
                            lines.push(format!("{{\"deal\":{deal},{}}}",
                                price_ranges(&nets, &log, m, other, counts[0], draws, swaps, &sets, &ranges_nets, &mut rng)));
                        }
                    }
                    "nll" => {
                        // The rows `gen` writes with the same seed, scored by --ranges.
                        let net = ranges_net.expect("--ranges");
                        let mut picked: Vec<usize> = (0..moments.len()).collect();
                        rng.shuffle(&mut picked);
                        for i in picked.into_iter().take(per_deal) {
                            let m = &moments[i];
                            let truth: Vec<[u8; 3]> = slots().map(|c| split(&m.game.hands, m.seat, c)).to_vec();
                            let v = m.game.view(m.seat);
                            let start = Instant::now();
                            net.deals(&v, 64, &mut Rng(rng.next()));
                            let secs = start.elapsed().as_secs_f64();
                            let lp = net.log_chance(&v, &truth, &mut rng);
                            // The same chance when the unseen cards are dealt at random.
                            let mut uniform = 0.0;
                            let sizes = [1, 2, 3].map(|o| v.public.hand_sizes[((m.seat + o) % 4) as usize] as f64);
                            deal_by_slots(&v, &mut rng, |slot, options, chosen| {
                                let room = [0, 1, 2].map(|k| sizes[k] - chosen.iter().map(|c| c[k] as f64).sum::<f64>());
                                let w: Vec<f64> = options.iter().map(|o| (0..3).map(|k| choose(room[k], o[k] as f64)).product()).collect();
                                let j = options.iter().position(|o| *o == truth[slot]).unwrap();
                                uniform += (w[j] / w.iter().sum::<f64>()).ln();
                                options.iter().map(|o| (*o == truth[slot]) as u8 as f64).collect()
                            });
                            lines.push(format!("{{\"deal\":{deal},\"nll\":{:.5},\"uniform\":{:.5},\"secs64\":{secs:.5}}}", -lp, -uniform));
                        }
                    }
                    "gen" => {
                        let mut picked: Vec<usize> = (0..moments.len()).collect();
                        rng.shuffle(&mut picked);
                        let mut bytes = Vec::new();
                        for i in picked.into_iter().take(per_deal) {
                            training_row(&moments[i], deal as u32, &mut rng, &mut bytes);
                        }
                        let mut out = out.lock().unwrap();
                        out.write_all(&bytes).unwrap();
                        continue;
                    }
                    "agree" => {
                        for _ in 0..per_deal.min(moments.len()) {
                            let m = &moments[rng.below(moments.len())];
                            lines.push(format!("{{\"deal\":{deal},{}}}", agree(&nets, &log, m, &mut rng)));
                        }
                    }
                    _ => panic!("unknown mode {mode}"),
                }
                let mut out = out.lock().unwrap();
                for l in lines {
                    writeln!(out, "{l}").unwrap();
                }
                out.flush().unwrap();
            });
        }
    });
}

/// With the true hands and the true exchange, every seat's rebuilt view must be the one
/// it had, so the greedy bot must repeat its move.
fn check(nets: &Nets, log: &[Event], moments: &[Moment]) -> String {
    let (mut moves, mut same, mut calls, mut same_calls, mut ruled_out) = (0, 0, 0, 0, 0);
    if let Some(last) = moments.last() {
        for e in &log[..last.past] {
            let v = past_view(&last.game, &e.before, e.before.current);
            moves += 1;
            same += (nets.act(&v, MASTER, None) == Some(e.action)) as usize;
            if let Some(c) = e.called {
                calls += 1;
                same_calls += (nets.calls_tichu(&v, MASTER) == c) as usize;
            }
        }
        let known = world(&last.game.view(last.seat), last.game.hands);
        let lw = log_weights(nets, &log[..last.past], last.seat, &[last.game.clone(), known], MASTER, &LEVELS);
        ruled_out = lw.iter().filter(|l| l[0] == f64::NEG_INFINITY).count();
        return format!("{{\"moves\":{moves},\"same\":{same},\"calls\":{calls},\"same_calls\":{same_calls},\
                        \"true_deal_ruled_out\":{ruled_out},\"lw_full\":{:.3},\"lw_known\":{:.3}}}", lw[0][0], lw[1][0]);
    }
    format!("{{\"moves\":{moves},\"same\":{same},\"ruled_out\":{ruled_out}}}")
}

fn survive(nets: &Nets, log: &[Event], m: &Moment, counts: &[usize], rng: &mut Rng) -> String {
    let v = m.game.view(m.seat);
    let worlds: Vec<Game> = (0..*counts.iter().max().unwrap()).map(|_| sample_world(&v, rng)).collect();
    let past = &log[..m.past];
    let events = past.iter().filter(|e| e.before.current != m.seat).count();
    let start = Instant::now();
    let lw = log_weights(nets, past, m.seat, &worlds, MASTER, &LEVELS);
    let secs = start.elapsed().as_secs_f64();
    let truth = log_weights(nets, past, m.seat, &[world(&v, m.game.hands)], MASTER, &LEVELS);
    let rows: Vec<String> = counts.iter().map(|n| {
        format!("\"{n}\":[[{}]]", truth_scores(m, &worlds[..*n], &lw[..*n], &truth[0]).join("],["))
    }).collect();
    let held: u32 = (1..4).map(|o| m.game.public.hand_sizes[(m.seat as usize + o) % 4] as u32).sum();
    format!("\"events\":{events},\"hidden\":{held},\"secs\":{secs:.3},{}", rows.join(","))
}

/// Which of the net's moves each search picks: in uniform deals, in 2,048 weighted ones
/// twice, and in 256 weighted ones first with the first run's seed.
fn agree(nets: &Nets, log: &[Event], m: &Moment, rng: &mut Rng) -> String {
    let cfg = Config::default();
    let v = m.game.view(m.seat);
    let mut ranked = Vec::new();
    nets.act(&v, MASTER, Some(&mut ranked));
    let (one, two) = (rng.next(), rng.next());
    let timed = |pick: &dyn Fn() -> Action| {
        let start = Instant::now();
        let at = pick();
        let at = ranked.iter().position(|a| *a == at).unwrap();
        format!("[{at},{:.4}]", start.elapsed().as_secs_f64())
    };
    let weighted = |pools: &[usize], seed| search_weighted(nets, &cfg, pools, &v, &ranked, &log[..m.past], seed);
    format!("\"uniform\":{},\"full\":{},\"again\":{},\"steps\":{}",
            timed(&|| search(nets, &cfg, &v, &ranked, one, None).unwrap()),
            timed(&|| weighted(&[2048], one)), timed(&|| weighted(&[2048], two)),
            timed(&|| weighted(&[256, 2048], one)))
}

/// What `other` gains over the move played: in the real hands, and the mean over a few
/// uniform deals and over a few drawn by weight, per softness.
fn reprice(nets: &Nets, log: &[Event], m: &Moment, other: Action, n: usize, draws: usize, rng: &mut Rng) -> String {
    let v = m.game.view(m.seat);
    let worlds: Vec<Game> = (0..n).map(|_| sample_world(&v, rng)).collect();
    let lw = log_weights(nets, &log[..m.past], m.seat, &worlds, MASTER, &LEVELS);
    let mut played = vec![m.game.clone()];
    played.extend(worlds[..draws].iter().cloned());
    let mut sizes = Vec::new();
    for k in 0..LEVELS.len() {
        let w = normalise(lw.iter().map(|l| l[k])).unwrap_or(vec![1.0 / n as f64; n]);
        sizes.push(format!("{:.1}", effective(&w)));
        played.extend(draw(&w, draws, rng).into_iter().map(|d| worlds[d].clone()));
    }
    let values = play_out(nets, &Config { compressed: false, ..Config::default() }, m.seat, &[m.action, other], &played, None).unwrap();
    let gain: Vec<f64> = values[1].iter().zip(&values[0]).map(|(a, b)| a - b).collect();
    let means: Vec<String> = gain[1..].chunks(draws)
        .map(|g| format!("{:.3}", g.iter().sum::<f64>() / draws as f64)).collect();
    let kind = if m.action == Action::Pass { 1 } else if other == Action::Pass { 2 } else { 0 };
    format!("\"events\":{},\"kind\":{kind},\"real\":{},\"drawn\":[{}],\"effective\":[{}]",
            m.past, gain[0], means.join(","), sizes.join(","))
}

/// The ranges of a hand, one number. Sets 0 to 4 each hold the one before:
/// 0 nothing; 1 aces, Dragon, Phoenix, Mahjong, Dog; 2 holds a bomb; 3 longest straight
/// (none, 5-6, 7+) and single cards up to the 10 (0 to 4+); 4 kings, queens, ranks held
/// at least twice and at least three times.
/// Sets 5 to 10 each add to set 1: 5 the straight; 6 the single cards; 7 both; 8 cards
/// from 2 to 6, 7 to jack, queens and kings; 9 highest pair and highest triple; 10 plays
/// to go out. Set 11 is the number of cards of every rank.
fn ranges(set: usize, hand: Cards) -> u64 {
    let n = |r: u8| of_rank(hand, r).count_ones() as u64;
    if set == 11 {
        return (2..=14).fold(hand >> 52 | 16, |key, r| key * 8 + n(r));
    }
    let mut key = 1;
    let mut add = |x: u64| key = key * 16 + x;
    if set >= 1 {
        add(n(14));
        add(hand >> 52);
    }
    if (2..=4).contains(&set) {
        add((bomb_count(hand) > 0) as u64);
    }
    if [3, 4, 5, 7].contains(&set) {
        let (mut run, mut longest) = (hand >> MAHJONG & 1, 0);
        for r in 2..=14 {
            run = if n(r) > 0 { run + 1 } else { 0 };
            longest = longest.max(run);
        }
        add(if longest < 5 { 0 } else if longest < 7 { 1 } else { 2 });
    }
    if [3, 4, 6, 7].contains(&set) {
        add((2..=10).filter(|r| n(*r) == 1).count().min(4) as u64);
    }
    let with = |k: u64| (2..=14).filter(move |r| n(*r) >= k);
    match set {
        4 => {
            add(n(13));
            add(n(12));
            add(with(2).count() as u64);
            add(with(3).count() as u64);
        }
        8 => {
            add((2..=6).map(n).sum());
            add((7..=11).map(n).sum());
            add(n(12) + n(13));
        }
        9 => {
            add(with(2).max().unwrap_or(0) as u64);
            add(with(3).max().unwrap_or(0) as u64);
        }
        10 => add(plays_to_go_out(hand)),
        _ => {}
    }
    key
}

/// About the fewest plays that empty a hand: at most one straight, then every rank at
/// once, with a pair in each triple's full house. The Phoenix is free; runs of pairs
/// are not joined.
fn plays_to_go_out(hand: Cards) -> u64 {
    let mut count = [0u8; 15];
    count[1] = (hand >> MAHJONG & 1) as u8;
    (2..=14).for_each(|r| count[r as usize] = of_rank(hand, r).count_ones() as u8);
    let plays = |from: usize, to: usize| {
        let (mut ranks, mut pairs, mut triples) = (0, 0, 0);
        for (r, n) in count.iter().enumerate() {
            let left = n - (from <= r && r <= to) as u8;
            ranks += (left > 0) as u64;
            pairs += (left == 2) as u64;
            triples += (left == 3) as u64;
        }
        ranks - pairs.min(triples) + (to > 0) as u64
    };
    let mut best = plays(1, 0);
    for from in 1..=10 {
        let end = (from..15).take_while(|r| count[*r] > 0).last().unwrap_or(0);
        for to in from + 4..=end {
            best = best.min(plays(from, to));
        }
    }
    best + (hand >> DRAGON & 1) + (hand >> DOG & 1)
}

/// A random deal with the ranges of `start` in all three hands: random exchanges of 1 to
/// 3 cards between two hidden hands, taken when the ranges and the hard facts still hold.
/// Every exchange is as likely as its reverse, so all such deals end up equally likely.
fn redeal(v: &View, start: &Game, set: usize, swaps: usize, rng: &mut Rng) -> Game {
    let p = v.public;
    let mut fixed = [0; 4];
    let mut void = [0; 4];
    for o in 1..4 {
        let s = (v.seat as usize + o) % 4;
        let card = v.given[o - 1];
        if card != NO_CARD {
            fixed[s] |= 1 << card & start.hands[s];
        }
        void[s] = (2..=14u8).filter(|r| p.history.wish_void[s] >> (r - 2) & 1 == 1)
            .fold(0, |m, r| m | of_rank(ALL_CARDS, r));
    }
    let mut hands = start.hands;
    let mut keys = hands.map(|h| ranges(set, h));
    let pick = |mut from: Cards, n: usize, rng: &mut Rng| {
        let mut out = 0;
        for _ in 0..n {
            let c = iter(from).nth(rng.below(from.count_ones() as usize)).unwrap();
            out |= 1 << c;
            from &= !(1 << c);
        }
        out
    };
    for _ in 0..swaps {
        let a = 1 + rng.below(3);
        let b = 1 + (a + rng.below(2)) % 3;
        let (a, b) = ((v.seat as usize + a) % 4, (v.seat as usize + b) % 4);
        let n = 1 + rng.below(3);
        let (from_a, from_b) = (hands[a] & !fixed[a], hands[b] & !fixed[b]);
        if from_a.count_ones().min(from_b.count_ones()) < n as u32 {
            continue;
        }
        let (x, y) = (pick(from_a, n, rng), pick(from_b, n, rng));
        let (new_a, new_b) = (hands[a] & !x | y, hands[b] & !y | x);
        if y & void[a] != 0 || x & void[b] != 0
            || ranges(set, new_a) != keys[a] || ranges(set, new_b) != keys[b] {
            continue;
        }
        (hands[a], hands[b]) = (new_a, new_b);
    }
    keys = hands.map(|h| ranges(set, h));
    debug_assert!(keys == start.hands.map(|h| ranges(set, h)));
    world(v, hands)
}

/// What `other` gains over the move played: in the real hands, in uniform deals, in deals
/// drawn by weight as `search_weighted` draws them, in deals drawn at softness 0.5 however
/// few count, and in the latter dealt again within each set of ranges. `stay`: share of the hidden cards that kept their seat.
#[allow(clippy::too_many_arguments)]
fn price_ranges(
    nets: &Nets, log: &[Event], m: &Moment, other: Action, n: usize, draws: usize, swaps: usize,
    sets: &[usize], ranges_nets: &[RangesNet], rng: &mut Rng,
) -> String {
    let v = m.game.view(m.seat);
    let worlds: Vec<Game> = (0..n).map(|_| sample_world(&v, rng)).collect();
    let weights = Weigher::new(nets, &log[..m.past], m.seat, MASTER).weigh(&worlds);
    let strong = normalise(weights.iter().map(|l| SOFTNESS[0] * l)).unwrap_or(vec![1.0 / n as f64; n]);
    let drawn = draw(&strong, draws, rng);
    let mut played = vec![m.game.clone()];
    played.extend(worlds[..draws].iter().cloned());
    played.extend(draw(&soften(&weights), draws, rng).into_iter().map(|d| worlds[d].clone()));
    played.extend(drawn.iter().map(|d| worlds[*d].clone()));
    let mut stay = Vec::new();
    for &set in sets.iter().filter(|s| **s >= 12) {
        // 12: each slot split as often as in the weighted deals, ignoring the others.
        // 13: as often as in the weighted deals that agree on the slots before (12 when
        // none do).
        let keys: Vec<Vec<[u8; 3]>> =
            worlds.iter().map(|w| slots().map(|c| split(&w.hands, m.seat, c)).to_vec()).collect();
        for _ in 0..draws {
            let g = deal_by_slots(&v, rng, |slot, options, chosen| {
                let tally = |deals: &mut dyn Iterator<Item = usize>| {
                    let mut t = vec![0.0; options.len()];
                    for d in deals {
                        if let Some(j) = options.iter().position(|o| *o == keys[d][slot]) {
                            t[j] += strong[d];
                        }
                    }
                    t
                };
                let marginal = tally(&mut (0..n));
                if set == 12 {
                    return marginal;
                }
                let same = tally(&mut (0..n).filter(|d| keys[*d][..slot] == *chosen));
                if same.iter().sum::<f64>() > 0.0 { same } else { marginal }
            });
            played.push(g);
        }
        stay.push("0".into());
    }
    for net in ranges_nets {
        played.extend(net.deals(&v, draws, rng));
        stay.push("0".into());
    }
    for &set in sets.iter().filter(|s| **s < 12) {
        let (mut kept, mut all) = (0, 0);
        for d in &drawn {
            let g = redeal(&v, &worlds[*d], set, swaps, rng);
            for s in (0..4).filter(|s| *s != m.seat as usize) {
                kept += (g.hands[s] & worlds[*d].hands[s]).count_ones();
                all += g.hands[s].count_ones();
            }
            played.push(g);
        }
        stay.push(format!("{:.3}", kept as f64 / all.max(1) as f64));
    }
    let values = play_out(nets, &Config { compressed: false, ..Config::default() }, m.seat, &[m.action, other], &played, None).unwrap();
    let gain: Vec<f64> = values[1].iter().zip(&values[0]).map(|(a, b)| a - b).collect();
    let means: Vec<String> = gain[1..].chunks(draws)
        .map(|g| format!("{:.3}", g.iter().sum::<f64>() / draws as f64)).collect();
    format!("\"events\":{},\"real\":{},\"drawn\":[{}],\"stay\":[{}]",
            m.past, gain[0], means.join(","), stay.join(","))
}

/// One training row: the net input of the seat to move, and per slot the true split, the
/// splits that fit and the room left in each hand. Layout, little-endian: deal u32,
/// features u16, labels 17 x u8, room 17 x 3 x u8, masks 17 x u64, then per feature an
/// index u16 and a value f32.
fn training_row(m: &Moment, deal: u32, rng: &mut Rng, out: &mut Vec<u8>) {
    let v = m.game.view(m.seat);
    let truth: Vec<[u8; 3]> = slots().map(|c| split(&m.game.hands, m.seat, c)).to_vec();
    let sizes = [1, 2, 3].map(|o| v.public.hand_sizes[((m.seat + o) % 4) as usize]);
    let (mut labels, mut rooms, mut masks) = (Vec::new(), Vec::new(), Vec::new());
    let g = deal_by_slots(&v, rng, |slot, options, chosen| {
        let mut mask = 0u64;
        options.iter().for_each(|o| mask |= 1 << index(*o));
        masks.push(mask);
        labels.push(index(truth[slot]) as u8);
        for k in 0..3 {
            rooms.push(sizes[k] - chosen.iter().map(|c| c[k]).sum::<u8>());
        }
        options.iter().map(|o| (*o == truth[slot]) as u8 as f64).collect()
    });
    assert!(slots().map(|c| split(&g.hands, m.seat, c)).to_vec() == truth, "the truth must fit");
    let mut input = SparseInput::default();
    featurize(&v, m.seat, &mut input);
    out.extend(deal.to_le_bytes());
    out.extend((input.index.len() as u16).to_le_bytes());
    out.extend(&labels);
    out.extend(&rooms);
    masks.iter().for_each(|m| out.extend(m.to_le_bytes()));
    for (i, x) in input.index.iter().zip(&input.value) {
        out.extend((*i as u16).to_le_bytes());
        out.extend(x.to_le_bytes());
    }
}

/// n choose k.
fn choose(n: f64, k: f64) -> f64 {
    (0..k as usize).map(|i| (n - i as f64) / (i as f64 + 1.0)).product()
}
