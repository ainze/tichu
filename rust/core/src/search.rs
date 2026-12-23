//! Value Search (ADR-0049): the policy's move against its next choices, each played
//! to the end of the round in the same imagined deals.
//!
//! All play-outs of a stage advance together, so their net inputs are evaluated in
//! one batch: each play-out stops at the next answer it needs from a net.

use crate::bot::{is_call, Nets, Question};
use crate::cards::*;
use crate::endgame::{is_solvable, Solver};
use crate::engine::{Action, Game, Pending, Public, Round, View};
use crate::features::featurize;
use crate::net::{Query, Scratch, SparseInput};
use std::time::Instant;

pub struct Config {
    /// Imagined deals after each stage; after all but the last, alternatives that
    /// lead by less than `min_lead` are dropped.
    pub stages: Vec<usize>,
    /// How many of the policy's next choices to compare.
    pub alternatives: usize,
    /// Points an alternative must lead by, and its paired t-statistic.
    pub min_lead: f64,
    pub min_t: f64,
    /// Play the deals out with the int8 net.
    pub compressed: bool,
    pub decile: usize,
    /// Also compare plays that differ only in suits, as before ADR-0055 (for matches).
    pub twins: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            stages: vec![4, 8, 16, 32, 64],
            alternatives: 2,
            min_lead: 10.0,
            min_t: 2.5,
            compressed: true,
            decile: 9,
            twins: false,
        }
    }
}

impl Config {
    /// The wider search (ADR-0054): four times the deals, three times the
    /// alternatives and a lower bar to leave the policy's move.
    pub fn wide() -> Self {
        Config {
            stages: vec![4, 8, 16, 32, 64, 128, 256],
            alternatives: 6,
            min_lead: 4.0,
            min_t: 2.0,
            ..Config::default()
        }
    }
}

/// Whether the move of this seat is searched: an on-turn play with a choice.
pub fn is_searched(v: &View) -> bool {
    if v.public.pending != Pending::None || v.public.is_bomb_window_seat(v.seat) {
        return false;
    }
    let mut plays = Vec::new();
    let pass = v.legal_plays(&mut plays);
    plays.len() + pass as usize > 1
}

/// What Grandmaster plays, and how it got there.
pub struct Answer {
    pub action: Action,
    /// With two seats left: whether the Endgame Solver finished within its limit.
    pub solved: Option<bool>,
}

/// Whether Grandmaster looks past the policy's answer at this Decision.
pub fn is_considered(v: &View) -> bool {
    is_searched(v) || is_solvable(v)
}

/// Grandmaster's move: the Value Search, and with two seats left the Endgame Solver,
/// which keeps the search's move when that is exactly best. `policy` is the policy's
/// own answer, `solver` None to leave the solver out. None when the deadline passed.
#[allow(clippy::too_many_arguments)]
pub fn grandmaster(
    nets: &Nets, cfg: &Config, v: &View, policy: Action, ranked: &[Action], seed: u64,
    deadline: Option<Instant>, deal: &mut dyn FnMut(&mut Rng) -> Game, solver: Option<&mut Solver>,
) -> Option<Answer> {
    let action = match is_searched(v) {
        true => search_in(nets, cfg, v, ranked, seed, deadline, deal)?,
        false => policy,
    };
    let Some(solver) = solver.filter(|_| is_solvable(v)) else {
        return Some(Answer { action, solved: None });
    };
    let best = solver.choose(v, action, ranked);
    Some(Answer { action: best.unwrap_or(action), solved: Some(best.is_some()) })
}

/// `ranked` without the plays that differ only in suits from an earlier one.
pub fn distinct(v: &View, ranked: &[Action]) -> Vec<Action> {
    let mut seen = Vec::new();
    let is_new = |a: &&Action| match a {
        Action::Play(c) | Action::Bomb(_, c) => {
            let outcome = outcome(v.hand, c);
            let new = !seen.contains(&outcome);
            if new {
                seen.push(outcome);
            }
            new
        }
        _ => true,
    };
    ranked.iter().filter(is_new).copied().collect()
}

/// The policy's move and the alternatives to compare it with.
pub fn candidates(cfg: &Config, v: &View, ranked: &[Action]) -> Vec<Action> {
    let mut out = if cfg.twins { ranked.to_vec() } else { distinct(v, ranked) };
    out.truncate(cfg.alternatives + 1);
    out
}

/// The move to play, given every legal move best first (`ranked`). None when the
/// deadline passed first.
pub fn search(
    nets: &Nets, cfg: &Config, v: &View, ranked: &[Action], seed: u64, deadline: Option<Instant>,
) -> Option<Action> {
    search_in(nets, cfg, v, ranked, seed, deadline, &mut |rng| sample_world(v, rng))
}

/// `search` in deals made by `deal`.
pub fn search_in(
    nets: &Nets, cfg: &Config, v: &View, ranked: &[Action], seed: u64, deadline: Option<Instant>,
    deal: &mut dyn FnMut(&mut Rng) -> Game,
) -> Option<Action> {
    let candidates = candidates(cfg, v, ranked);
    if candidates.len() == 1 {
        return Some(candidates[0]);
    }
    let mut rng = Rng(seed);
    let mut live: Vec<usize> = (0..candidates.len()).collect();
    let mut values = vec![Vec::new(); candidates.len()];
    let mut done = 0;
    // With two seats left every imagined deal is the true one: play it out once.
    let stages = if is_solvable(v) { &[1][..] } else { &cfg.stages };
    for (i, stage) in stages.iter().enumerate() {
        let worlds: Vec<Game> = (done..*stage).map(|_| deal(&mut rng)).collect();
        let moves: Vec<Action> = live.iter().map(|c| candidates[*c]).collect();
        let block = play_out(nets, cfg, v.seat, &moves, &worlds, deadline)?;
        for (c, block) in live.iter().zip(block) {
            values[*c].extend(block);
        }
        done = *stage;
        if i + 1 < stages.len() {
            live.retain(|c| *c == 0 || lead(&values[*c], &values[0]).0 >= cfg.min_lead);
        }
        if live.len() == 1 {
            return Some(candidates[0]);
        }
    }
    let mut best = (0, f64::NEG_INFINITY);
    for c in live.into_iter().skip(1) {
        let (mean, t) = lead(&values[c], &values[0]);
        if mean >= cfg.min_lead && t >= cfg.min_t && mean > best.1 {
            best = (c, mean);
        }
    }
    Some(candidates[best.0])
}

/// Mean of `a - b` and its t-statistic (infinite for a single deal).
fn lead(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len() as f64;
    let mean = a.iter().zip(b).map(|(a, b)| a - b).sum::<f64>() / n;
    let square = a.iter().zip(b).map(|(a, b)| (a - b - mean).powi(2)).sum::<f64>();
    let se = (square / (n - 1.0)).sqrt() / n.sqrt();
    (mean, if se > 0.0 { mean / se } else { f64::INFINITY })
}

/// `[candidate][world]`: points for `seat`'s team minus the other team's after each
/// candidate in each world. None when the deadline passed.
pub fn play_out(
    nets: &Nets, cfg: &Config, seat: u8, candidates: &[Action], worlds: &[Game],
    deadline: Option<Instant>,
) -> Option<Vec<Vec<f64>>> {
    let starts: Vec<(Game, Start)> = candidates
        .iter()
        .flat_map(|c| worlds.iter().map(|w| (w.clone(), Start::Act(*c))))
        .collect();
    play_out_starts(nets, cfg, seat, starts, worlds.len(), deadline)
}

/// How a play-out begins from its world.
#[derive(Clone, Copy, Debug)]
pub enum Start {
    /// The next actor takes this action (a Tichu ask first, as in play).
    Act(Action),
    /// An out-of-turn bomb, at any moment the trick is open.
    Interrupt(Action),
    /// Nobody acts first; the seats in the mask are not asked to call Tichu again.
    Continue(u8),
}

/// Like `play_out`, from prepared starts: `per` starts make one candidate's row.
pub fn play_out_starts(
    nets: &Nets, cfg: &Config, seat: u8, starts: Vec<(Game, Start)>, per: usize,
    deadline: Option<Instant>,
) -> Option<Vec<Vec<f64>>> {
    let net = if cfg.compressed { &nets.fast } else { &nets.policy };
    let mut runs: Vec<PlayOut> = starts.into_iter().map(|(w, s)| PlayOut::begin(w, s)).collect();
    let (mut out, mut s) = (Vec::new(), Scratch::default());
    loop {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        // The Tichu asks first: they leave their run waiting for a move or finished.
        let asking: Vec<usize> =
            (0..runs.len()).filter(|i| matches!(runs[*i].need, Need::Call(_))).collect();
        if !asking.is_empty() {
            let rows: Vec<&SparseInput> = asking.iter().map(|i| &runs[*i].question.input).collect();
            nets.tichu.logits(&rows, cfg.decile, &mut out, &mut s);
            for (i, logits) in asking.iter().zip(out.chunks_exact(2)) {
                runs[*i].answer_call(is_call(logits));
            }
        }
        let moving: Vec<usize> =
            (0..runs.len()).filter(|i| matches!(runs[*i].need, Need::Move)).collect();
        if moving.is_empty() {
            if runs.iter().all(|r| matches!(r.need, Need::Nothing)) {
                break;
            }
            continue;
        }
        let rows: Vec<Query> = moving.iter().map(|i| runs[*i].question.query()).collect();
        let counts: Vec<usize> = rows.iter().map(|r| r.wanted.len()).collect();
        net.logits(&rows, cfg.decile, &mut out, &mut s);
        let mut at = 0;
        for (i, n) in moving.iter().zip(counts) {
            runs[*i].answer_move(&out[at..at + n]);
            at += n;
        }
    }
    let team = seat as usize % 2;
    let value = |r: &PlayOut| {
        let scores = r.round.game.public.scores;
        (scores[team] - scores[1 - team]) as f64
    };
    Some(runs.chunks(per.max(1)).map(|r| r.iter().map(value).collect()).collect())
}

enum Need {
    Move,
    /// Whether the seat calls Tichu before this, its first play.
    Call(Action),
    /// The round is over.
    Nothing,
}

/// One round being played out by the policy on all four seats.
struct PlayOut {
    round: Round,
    /// Bit per seat whose Tichu Call is settled.
    asked: u8,
    question: Question,
    need: Need,
}

impl PlayOut {
    fn start(world: Game, first: Action) -> Self {
        let asked = world.public.asked_tichu() | world.public.grand;
        let mut run = PlayOut {
            round: Round::new(world),
            asked,
            question: Question::default(),
            need: Need::Nothing,
        };
        if !run.ask_call(first) {
            run.play(first);
        }
        run
    }

    fn begin(world: Game, start: Start) -> Self {
        match start {
            Start::Act(first) => PlayOut::start(world, first),
            Start::Interrupt(bomb) => {
                let mut run = PlayOut::start_idle(world, 0);
                if !run.round.interrupt(bomb) {
                    run.resume();
                }
                run
            }
            Start::Continue(asked) => {
                let mut run = PlayOut::start_idle(world, asked);
                run.resume();
                run
            }
        }
    }

    fn start_idle(world: Game, asked: u8) -> Self {
        let asked = world.public.asked_tichu() | world.public.grand | asked;
        PlayOut { round: Round::new(world), asked, question: Question::default(), need: Need::Nothing }
    }

    /// Go on to the next Decision with a choice, nobody having acted.
    fn resume(&mut self) {
        let view = self.round.game.view(self.round.next_actor().0);
        match self.question.ask(&view) {
            None => self.need = Need::Move,
            Some(only) => {
                let action = only.expect("a seat to act has a legal move");
                if !self.ask_call(action) {
                    self.play(action);
                }
            }
        }
    }

    fn answer_move(&mut self, logits: &[f32]) {
        let action = self.question.best(&self.view(), logits);
        if !self.ask_call(action) {
            self.play(action);
        }
    }

    fn answer_call(&mut self, call: bool) {
        let Need::Call(action) = std::mem::replace(&mut self.need, Need::Nothing) else { return };
        let (actor, _) = self.round.next_actor();
        if call {
            self.round.game.public.tichu |= 1 << actor;
        }
        self.play(action);
    }

    fn view(&self) -> View<'_> {
        self.round.game.view(self.round.next_actor().0)
    }

    /// Before a seat's first card it may call Tichu. Returns whether to ask the net.
    fn ask_call(&mut self, action: Action) -> bool {
        let (actor, _) = self.round.next_actor();
        let p = &self.round.game.public;
        if p.pending != Pending::None || action == Action::Pass || self.asked >> actor & 1 == 1 {
            return false;
        }
        self.asked |= 1 << actor;
        featurize(&self.round.game.view(actor), p.current, &mut self.question.input);
        self.need = Need::Call(action);
        true
    }

    /// Apply `action`, then go on to the next Decision with a choice.
    fn play(&mut self, mut action: Action) {
        loop {
            if self.round.apply(action) {
                self.need = Need::Nothing;
                return;
            }
            let view = self.round.game.view(self.round.next_actor().0);
            match self.question.ask(&view) {
                None => {
                    self.need = Need::Move;
                    return;
                }
                Some(only) => action = only.expect("a seat to act has a legal move"),
            }
            if self.ask_call(action) {
                return;
            }
        }
    }
}

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// 0..n
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

const MAX_REJECTIONS: usize = 2000;

/// Why no deal fits what `v` shows, or None when it is consistent.
pub fn inconsistent(v: &View) -> Option<String> {
    let p = v.public;
    let seen = v.hand | p.played();
    let hidden: u32 = (1..4).map(|o| p.hand_sizes[((v.seat + o) % 4) as usize] as u32).sum();
    let unseen = 56 - seen.count_ones();
    if hidden != unseen {
        return Some(format!("the other hands hold {hidden} cards, but {unseen} are unseen"));
    }
    None
}

/// A uniformly random deal of the unseen cards that fits the hard facts: cards this
/// seat passed stay with their receiver until played, and a seat proven out of a rank
/// by a wish holds none of it.
pub fn sample_world(v: &View, rng: &mut Rng) -> Game {
    let p = v.public;
    let seen = v.hand | p.played();
    let others = [1u8, 2, 3].map(|o| ((v.seat + o) % 4) as usize);
    let mut pinned = [0; 4];
    for (seat, card) in others.iter().zip(v.given) {
        if card != NO_CARD && seen >> card & 1 == 0 {
            pinned[*seat] |= 1 << card;
        }
    }
    let mut free: Vec<u8> = iter(ALL_CARDS & !seen & !pinned.iter().fold(0, |a, b| a | b)).collect();
    let room = others.map(|s| (p.hand_sizes[s] as usize).saturating_sub(pinned[s].count_ones() as usize));
    assert_eq!(room.iter().sum::<usize>(), free.len(), "inconsistent observation");
    let void = others.map(|s| {
        let ranks = (2..=14).filter(|r| p.history.wish_void[s] >> (r - 2) & 1 == 1);
        ranks.fold(0, |m, r| m | of_rank(ALL_CARDS, r))
    });
    let constrained = free.iter().any(|c| void.iter().any(|m| m >> c & 1 == 1));

    let mut dealt = [0; 3];
    let mut fits = false;
    for _ in 0..if constrained { MAX_REJECTIONS } else { 1 } {
        rng.shuffle(&mut free);
        let mut rest = free.as_slice();
        for (hand, n) in dealt.iter_mut().zip(room) {
            let (mine, others) = rest.split_at(n);
            *hand = mine.iter().fold(0, |m: Cards, c| m | 1 << c);
            rest = others;
        }
        fits = dealt.iter().zip(void).all(|(hand, void)| hand & void == 0);
        if fits {
            break;
        }
    }
    if constrained && !fits {
        dealt = weighted_deal(&mut free, room, void, rng);
    }
    let mut hands = pinned;
    hands[v.seat as usize] = v.hand;
    for (s, hand) in others.iter().zip(dealt) {
        hands[*s] |= hand;
    }
    world(v, hands)
}

/// When random deals keep failing: the most constrained cards first, each to an
/// allowed seat in proportion to its room.
fn weighted_deal(free: &mut [u8], mut room: [usize; 3], void: [Cards; 3], rng: &mut Rng) -> [Cards; 3] {
    let mut hands = [0; 3];
    free.sort_by_key(|c| std::cmp::Reverse(void.iter().filter(|m| *m >> c & 1 == 1).count()));
    for c in free.iter() {
        let mut weight = [0, 1, 2].map(|s| if void[s] >> c & 1 == 1 { 0 } else { room[s] });
        if weight == [0; 3] {
            weight = room;
        }
        let mut at = rng.below(weight.iter().sum());
        let seat = (0..3).find(|s| {
            let here = at < weight[*s];
            at = at.wrapping_sub(weight[*s]);
            here
        });
        let seat = seat.expect("room for every card");
        hands[seat] |= 1 << c;
        room[seat] -= 1;
    }
    hands
}

/// The full state when the hands are `hands`, with the part of the exchange that
/// `v`'s seat knows.
pub fn world(v: &View, hands: [Cards; 4]) -> Game {
    let mut received = [[NO_CARD; 3]; 4];
    received[v.seat as usize] = v.received;
    for (o, card) in v.given.iter().enumerate() {
        received[(v.seat as usize + o + 1) % 4][2 - o] = *card;
    }
    let public: Public = v.public.clone();
    Game { hands, public, received }
}
