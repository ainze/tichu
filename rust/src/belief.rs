//! How well an imagined deal explains what the other seats did so far (test code for
//! docs/notes/2026-12-14-belief-weighted-deals.md).

use crate::bot::{Nets, Question};
use crate::cards::*;
use crate::engine::{Action, Game, Pending, Public, Round, View};
use crate::features::featurize;
use crate::kernels::MAX_BATCH;
use crate::net::{Query, Scratch, SparseInput};
use crate::search::{play_out, sample_world, world, Config, Rng};
use std::collections::{hash_map::Entry, BTreeMap, HashMap};

/// One on-turn play or pass, and the public state it was made in.
#[derive(Clone)]
pub struct Event {
    pub before: Public,
    pub action: Action,
    /// The Tichu answer given just before it; None when not asked.
    pub called: Option<bool>,
}

/// Share of every move's probability spread evenly over the legal moves.
pub const FLOOR: f64 = 0.01;

/// The view `seat` had at `before`, if `world` is the deal now.
pub fn past_view<'a>(world: &Game, before: &'a Public, seat: u8) -> View<'a> {
    let now = world.view(seat);
    let s = seat as usize;
    let since: Cards = world.public.played_by[s] & !before.played_by[s];
    View { seat, hand: world.hands[s] | since, public: before, received: now.received, given: now.given }
}

/// A round that keeps the log of its on-turn plays and passes.
pub struct Logged {
    pub round: Round,
    pub log: Vec<Event>,
    /// Bit per seat whose Tichu Call is settled.
    asked: u8,
}

impl Logged {
    pub fn new(start: Game) -> Self {
        let asked = start.public.grand;
        Logged { round: Round::new(start), log: Vec::new(), asked }
    }

    /// Apply the next actor's move; `calls` answers the Tichu question when it is that
    /// seat's first play. Returns whether the round is over.
    pub fn play(&mut self, action: Action, mut calls: impl FnMut(&View) -> bool) -> bool {
        let (actor, in_window) = self.round.next_actor();
        let before = self.round.game.public.clone();
        let on_turn =
            !in_window && before.pending == Pending::None && !before.is_bomb_window_seat(actor);
        let mut called = None;
        if before.pending == Pending::None && action != Action::Pass && self.asked >> actor & 1 == 0 {
            self.asked |= 1 << actor;
            let call = calls(&self.round.game.view(actor));
            self.round.game.public.tichu |= (call as u8) << actor;
            called = Some(call);
        }
        if on_turn {
            self.log.push(Event { before, action, called });
        }
        self.round.apply(action)
    }
}

/// What a seat's past views depend on besides the log: its hand and the known exchange.
type Holding = (u8, Cards, [[u8; 3]; 4]);

/// Log weights of deals against one log, from every move that `seat` did not make
/// itself. A deal's weight is the product of three seats' own, so each holding is
/// asked once.
pub struct Weigher<'a> {
    nets: &'a Nets,
    log: &'a [Event],
    seat: u8,
    decile: usize,
    known: HashMap<Holding, f64>,
}

impl<'a> Weigher<'a> {
    pub fn new(nets: &'a Nets, log: &'a [Event], seat: u8, decile: usize) -> Self {
        Weigher { nets, log, seat, decile, known: HashMap::new() }
    }

    /// Log weight of each deal at softness 1. Minus infinity when a move was illegal in it.
    pub fn weigh(&mut self, worlds: &[Game]) -> Vec<f64> {
        let others = [1, 2, 3].map(|o| (self.seat + o) % 4);
        let holding = |w: &Game, s: u8| (s, w.hands[s as usize], w.received);
        for s in others {
            let mut new: Vec<&Game> = Vec::new();
            for w in worlds {
                if let Entry::Vacant(e) = self.known.entry(holding(w, s)) {
                    e.insert(0.0);
                    new.push(w);
                }
            }
            for block in new.chunks(MAX_BATCH) {
                for (w, l) in block.iter().zip(self.ask(s, block)) {
                    self.known.insert(holding(w, s), l);
                }
            }
        }
        worlds.iter().map(|w| others.iter().map(|s| self.known[&holding(w, *s)]).sum()).collect()
    }

    /// The log weight of `actor`'s own moves in each of at most `MAX_BATCH` deals.
    fn ask(&self, actor: u8, worlds: &[&Game]) -> Vec<f64> {
        let mut weights = vec![0.0; worlds.len()];
        let mut asked: Vec<Question> = worlds.iter().map(|_| Question::default()).collect();
        let mut inputs: Vec<SparseInput> = vec![SparseInput::default(); worlds.len()];
        let (mut out, mut s) = (Vec::new(), Scratch::default());
        let term = |p: f64, options: f64| ((1.0 - FLOOR) * p + FLOOR / options).ln();
        for e in self.log.iter().filter(|e| e.before.current == actor) {
            debug_assert!(e.before.pending == Pending::None);
            // Deals already ruled out cost nothing more.
            let live: Vec<usize> =
                (0..worlds.len()).filter(|i| weights[*i] > f64::NEG_INFINITY).collect();
            let mut rows = Vec::new();
            for i in &live {
                match asked[*i].ask(&past_view(worlds[*i], &e.before, actor)) {
                    None => rows.push(*i),
                    Some(only) if only == Some(e.action) => {}
                    Some(_) => weights[*i] = f64::NEG_INFINITY,
                }
            }
            if !rows.is_empty() {
                let queries: Vec<Query> = rows.iter().map(|i| asked[*i].query()).collect();
                self.nets.fast.logits(&queries, self.decile, &mut out, &mut s);
                let mut at = 0;
                for i in &rows {
                    let n = asked[*i].options();
                    let p = asked[*i].probability(&e.action, &out[at..at + n]);
                    at += n;
                    weights[*i] += if p < 0.0 { f64::NEG_INFINITY } else { term(p, n as f64) };
                }
            }
            if let Some(called) = e.called {
                for i in &live {
                    featurize(&past_view(worlds[*i], &e.before, actor), actor, &mut inputs[*i]);
                }
                let rows: Vec<&SparseInput> = live.iter().map(|i| &inputs[*i]).collect();
                if !rows.is_empty() {
                    self.nets.tichu.logits(&rows, self.decile, &mut out, &mut s);
                    for (i, l) in live.iter().zip(out.chunks_exact(2)) {
                        let yes = 1.0 / (1.0 + (l[0] as f64 - l[1] as f64).exp());
                        weights[*i] += term(if called { yes } else { 1.0 - yes }, 2.0);
                    }
                }
            }
        }
        weights
    }
}

/// `[world][softness]`: log weight of each deal.
pub fn log_weights(
    nets: &Nets, log: &[Event], seat: u8, worlds: &[Game], decile: usize, softness: &[f64],
) -> Vec<Vec<f64>> {
    let all = Weigher::new(nets, log, seat, decile).weigh(worlds);
    all.into_iter().map(|l| softness.iter().map(|s| s * l).collect()).collect()
}

/// Normalised weights from log weights; None when every deal is ruled out.
pub fn normalise(log_weights: impl Iterator<Item = f64> + Clone) -> Option<Vec<f64>> {
    let top = log_weights.clone().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return None;
    }
    let w: Vec<f64> = log_weights.map(|l| (l - top).exp()).collect();
    let sum: f64 = w.iter().sum();
    Some(w.into_iter().map(|w| w / sum).collect())
}

/// How many equally weighted deals the normalised weights are worth.
pub fn effective(w: &[f64]) -> f64 {
    1.0 / w.iter().map(|w| w * w).sum::<f64>()
}

/// Softness tried in turn until enough deals count; after the last, all count the same.
pub const SOFTNESS: [f64; 4] = [0.5, 0.25, 0.125, 0.0625];
pub const MIN_EFFECTIVE: f64 = 32.0;

/// The weights at the first softness that leaves `MIN_EFFECTIVE` deals.
pub fn soften(log_weights: &[f64]) -> Vec<f64> {
    for s in SOFTNESS {
        match normalise(log_weights.iter().map(|l| s * l)) {
            Some(w) if effective(&w) >= MIN_EFFECTIVE => return w,
            Some(_) => {}
            None => break,
        }
    }
    vec![1.0 / log_weights.len() as f64; log_weights.len()]
}

/// `n` deals drawn in proportion to `w`, evenly spaced from one random offset, in
/// random order: a heavy deal comes more than once.
pub fn draw(w: &[f64], n: usize, rng: &mut Rng) -> Vec<usize> {
    let offset = rng.below(1 << 30) as f64 / (1u64 << 30) as f64;
    let (mut at, mut sum) = (0, w[0]);
    let mut drawn: Vec<usize> = (0..n)
        .map(|d| {
            let target = (d as f64 + offset) / n as f64;
            while sum < target && at + 1 < w.len() {
                at += 1;
                sum += w[at];
            }
            at
        })
        .collect();
    rng.shuffle(&mut drawn);
    drawn
}

/// `search` in weighted deals. Each step weighs a pool of deals (`pools`, each holding
/// the one before) and compares the moves in deals drawn from it: 4, 8, 16 in all steps
/// but the last, `cfg.stages` in the last. An alternative dropped in one step does not
/// reach the next. The last step does not depend on the ones before.
pub fn search_weighted(
    nets: &Nets, cfg: &Config, pools: &[usize], v: &View, ranked: &[Action], log: &[Event], seed: u64,
) -> Action {
    let candidates = &ranked[..ranked.len().min(cfg.alternatives + 1)];
    let mut rng = Rng(seed);
    let mut live: Vec<usize> = (0..candidates.len()).collect();
    let mut weigher = Weigher::new(nets, log, v.seat, cfg.decile);
    let (mut pool, mut weights): (Vec<Game>, Vec<f64>) = (Vec::new(), Vec::new());
    for (step, size) in pools.iter().enumerate() {
        let more: Vec<Game> = (pool.len()..*size).map(|_| sample_world(v, &mut rng)).collect();
        weights.extend(weigher.weigh(&more));
        pool.extend(more);
        let last = step + 1 == pools.len();
        let stages: &[usize] = if last { &cfg.stages } else { &[4, 8, 16] };
        let drawn = draw(&soften(&weights), *stages.last().unwrap(), &mut Rng(seed ^ *size as u64));
        // `[deal of the pool]`: the outcome of every candidate still compared.
        let mut played: HashMap<usize, Vec<f64>> = HashMap::new();
        for (i, stage) in stages.iter().enumerate() {
            let mut new: Vec<usize> = drawn[..*stage].to_vec();
            new.sort_unstable();
            new.dedup();
            new.retain(|d| !played.contains_key(d));
            if !new.is_empty() {
                let moves: Vec<Action> = live.iter().map(|c| candidates[*c]).collect();
                let worlds: Vec<Game> = new.iter().map(|d| pool[*d].clone()).collect();
                let values = play_out(nets, cfg, v.seat, &moves, &worlds, None).unwrap();
                for (k, d) in new.iter().enumerate() {
                    let mut row = vec![0.0; candidates.len()];
                    live.iter().zip(&values).for_each(|(c, v)| row[*c] = v[k]);
                    played.insert(*d, row);
                }
            }
            if last && i + 1 == stages.len() {
                break;
            }
            live.retain(|c| *c == 0 || lead(&drawn[..*stage], &played, *c).0 >= cfg.min_lead);
            if live.len() == 1 {
                return candidates[0];
            }
        }
        if last {
            let mut best = (0, f64::NEG_INFINITY);
            for c in live.iter().skip(1) {
                let (mean, t) = lead(&drawn, &played, *c);
                if mean >= cfg.min_lead && t >= cfg.min_t && mean > best.1 {
                    best = (*c, mean);
                }
            }
            return candidates[best.0];
        }
    }
    candidates[0]
}

/// Mean lead of candidate `c` over the first in the deals `drawn`, and its t-statistic.
/// A deal drawn k times is one deal of weight k, not k deals.
fn lead(drawn: &[usize], played: &HashMap<usize, Vec<f64>>, c: usize) -> (f64, f64) {
    let mut times: BTreeMap<usize, f64> = BTreeMap::new();
    drawn.iter().for_each(|d| *times.entry(*d).or_default() += 1.0 / drawn.len() as f64);
    let gain = |d: &usize| played[d][c] - played[d][0];
    let mean: f64 = times.iter().map(|(d, w)| w * gain(d)).sum();
    let squares: f64 = times.values().map(|w| w * w).sum();
    if squares > 0.999 {
        return (mean, 0.0); // one deal proves nothing
    }
    let var: f64 = times.iter().map(|(d, w)| w * (gain(d) - mean).powi(2)).sum::<f64>() / (1.0 - squares);
    let se = (var * squares).sqrt();
    (mean, if se > 0.0 { mean / se } else { f64::INFINITY })
}

/// The order in which a deal is made: Dragon, Phoenix, Mahjong, Dog, then the ranks from
/// ace down to 2.
pub fn slots() -> [Cards; 17] {
    let mut out = [0; 17];
    for (i, c) in [DRAGON, PHOENIX, MAHJONG, DOG].iter().enumerate() {
        out[i] = 1 << c;
    }
    for r in 2..=14u8 {
        out[4 + (14 - r) as usize] = of_rank(ALL_CARDS, r);
    }
    out
}

/// How many cards of `cards` each other seat holds, next seat first.
pub fn split(hands: &[Cards; 4], seat: u8, cards: Cards) -> [u8; 3] {
    [1, 2, 3].map(|o| (hands[((seat + o) % 4) as usize] & cards).count_ones() as u8)
}

/// A deal made slot by slot: for every slot `choose` gets the splits of its unseen
/// cards that still fit (hand sizes, known passed cards, wishes not followed) and the
/// splits chosen so far, and returns a weight for each. Suits are dealt at random.
pub fn deal_by_slots(
    v: &View, rng: &mut Rng, mut choose: impl FnMut(usize, &[[u8; 3]], &[[u8; 3]]) -> Vec<f64>,
) -> Game {
    let p = v.public;
    let others = [1u8, 2, 3].map(|o| ((v.seat + o) % 4) as usize);
    let unseen = ALL_CARDS & !v.hand & !p.played();
    let mut pinned = [0; 3];
    for (k, card) in v.given.iter().enumerate() {
        if *card != NO_CARD && unseen >> card & 1 == 1 {
            pinned[k] |= 1 << card;
        }
    }
    let void = others.map(|s| {
        (2..=14u8).filter(|r| p.history.wish_void[s] >> (r - 2) & 1 == 1)
            .fold(0, |m, r| m | of_rank(ALL_CARDS, r))
    });
    let mut room = others.map(|s| p.hand_sizes[s] as i32);
    let mut hands = [0; 4];
    hands[v.seat as usize] = v.hand;
    let mut chosen: Vec<[u8; 3]> = Vec::new();
    let all = slots();
    for (i, cards) in all.iter().enumerate() {
        let here = unseen & cards;
        let n = here.count_ones() as u8;
        // What each seat may still get after this slot: unseen, not a wished rank it
        // did not play, not passed to another seat.
        let later = all[i + 1..].iter().fold(0, |m, c| m | c) & unseen;
        let pins = pinned.iter().fold(0, |m, p| m | p);
        let allowed = [0, 1, 2].map(|k| later & !void[k] & (!pins | pinned[k]));
        let mut options = Vec::new();
        for a in 0..=n {
            for b in 0..=n - a {
                let x = [a, b, n - a - b];
                let fits = (0..3).all(|k| {
                    let need = (pinned[k] & here).count_ones() as u8;
                    x[k] as i32 <= room[k] && x[k] >= need && (x[k] == 0 || void[k] & here == 0)
                }) && (1..8).all(|set: usize| {
                    // Hall: the seats in `set` can still be filled from what they may get.
                    let seats = (0..3).filter(|k| set >> k & 1 == 1);
                    let want: i32 = seats.clone().map(|k| room[k] - x[k] as i32).sum();
                    want <= seats.fold(0, |m, k| m | allowed[k]).count_ones() as i32
                });
                if fits {
                    options.push(x);
                }
            }
        }
        assert!(!options.is_empty(), "no split fits");
        let mut w = choose(i, &options, &chosen);
        if w.iter().sum::<f64>() <= 0.0 {
            w = vec![1.0; options.len()];
        }
        let mut at = rng.below(1 << 30) as f64 / (1u64 << 30) as f64 * w.iter().sum::<f64>();
        let pick = (0..options.len()).find(|j| { at -= w[*j]; at < 0.0 }).unwrap_or(options.len() - 1);
        let x = options[pick];
        let mut free: Vec<u8> = iter(here & !pinned.iter().fold(0, |m, p| m | p)).collect();
        rng.shuffle(&mut free);
        for k in 0..3 {
            let mine = pinned[k] & here;
            let take = x[k] as usize - mine.count_ones() as usize;
            hands[others[k]] |= mine | free.drain(..take).fold(0, |m: Cards, c| m | 1 << c);
            room[k] -= x[k] as i32;
        }
        chosen.push(x);
    }
    assert!(room == [0; 3] && hands.iter().map(|h| h.count_ones()).sum::<u32>() == hands.iter().fold(0, |m: Cards, h| m | h).count_ones());
    world(v, hands)
}
