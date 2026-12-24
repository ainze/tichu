//! Game Review: how many points a move cost, judged from what its seat could see.
//!
//! The move played and the policy's next choices are played to the end of the round
//! in the same imagined deals, exactly as the Value Search does (ADR-0049), but every
//! candidate runs through every deal and all the numbers come back. Each candidate
//! can also be played once in the real deal, which says whether the result was luck.
//!
//! With two seats left nothing is hidden, and every candidate gets its exact result
//! under best play by both instead (ADR-0056).

use crate::bot::Nets;
use crate::cards::Kind;
use crate::cards::{iter, Cards, ALL_CARDS, NO_CARD};
use crate::endgame::{is_open, is_solvable, open_round, Solver};
use crate::engine::{Action, Game, Pending, View};
use crate::search::{is_searched, play_out_starts, Config, Rng, Start};
use std::time::Instant;

/// One scored move. Points are the round's result: the reviewed seat's team minus the
/// other team's, over the whole round (tricks already taken included), Tichu bonuses
/// and double wins included; the match score before the round is left out.
#[derive(Clone, Debug)]
pub struct Scored {
    pub choice: Choice,
    /// Its place in the policy's ranking, 0 = the policy's own move.
    pub policy_rank: usize,
    pub mean: f64,
    /// Mean lead over the played move, paired by deal, and its t-statistic
    /// (infinite when every deal agrees, as with a single deal).
    pub lead: f64,
    pub t: f64,
    /// Share of deals where it scores more than the played move.
    pub wins: f64,
    /// Its result in the real deal, when the real hands were given.
    pub real: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Review {
    pub candidates: Vec<Scored>,
    /// Indexes into `candidates`.
    pub played: usize,
    pub best: usize,
    pub deals: usize,
    /// The points are the Endgame Solver's, not play-outs by the policy.
    pub exact: bool,
    /// Per seat and card, the share of the imagined deals where that seat holds it
    /// (0 for the reviewed seat): the opponents' likely cards as the review saw them.
    pub holds: [[f32; 56]; 4],
}

impl Review {
    /// Points the played move gave up against the best candidate (0 when it is best).
    pub fn points_lost(&self) -> f64 {
        self.candidates[self.best].lead
    }
}

/// Why a Decision cannot be reviewed.
#[derive(Debug, PartialEq)]
pub enum Refusal {
    /// Not an on-turn play with a choice, a Wish or a Dragon gift (calls, Schupfen and
    /// Bomb Windows are not reviewed).
    NotReviewed,
    /// The played move is not a legal move here.
    NotLegal,
    /// The deadline passed.
    Timeout,
}

/// A reviewed choice: a move (play, Pass, Wish, Dragon gift, bomb, Schupfen) or a call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Choice {
    Move(Action),
    /// Call Tichu now (true) or play the first card without calling (false).
    Tichu(bool),
    /// Call Grand Tichu on the first eight cards, or not.
    Grand(bool),
}

/// The Decision of `v`'s seat, where `played` was played. `ranked` is every legal move,
/// the policy's best first; the `alternatives` best of them are scored next to the
/// played move in `deals` deals made by `deal`. `real` is the true deal, if known.
///
/// On-turn plays, the Wish, the Dragon gift, out-of-turn bombs (against not bombing)
/// and Schupfen (against the policy's pass and its variants) are reviewed.
#[allow(clippy::too_many_arguments)]
pub fn review(
    nets: &Nets, cfg: &Config, v: &View, played: Action, ranked: &[Action], alternatives: usize,
    deals: usize, seed: u64, deadline: Option<Instant>, deal: &mut dyn FnMut(&mut Rng) -> Game,
    real: Option<&Game>,
) -> Result<Review, Refusal> {
    if !is_reviewed(v) {
        return Err(Refusal::NotReviewed);
    }
    let mut ranked = ranked.to_vec();
    let rank_of_played = match find(&ranked, &played) {
        Some(r) => r,
        // A Schupfen of the player's own: any three distinct held cards.
        None if is_schupfen_of(v, &played) => {
            ranked.push(played);
            ranked.len() - 1
        }
        None => return Err(Refusal::NotLegal),
    };
    // The played move first, then the policy's best that are not it.
    let mut ranks = vec![rank_of_played];
    ranks.extend((0..ranked.len()).filter(|r| *r != rank_of_played).take(alternatives));
    let choices: Vec<(Choice, usize)> = ranks.iter().map(|r| (Choice::Move(ranked[*r]), *r)).collect();
    if is_open(v) {
        // Too long an ending to solve is played out like any other Decision.
        if let Some(solved) = solve(v, &choices, &ranked, deadline)? {
            return Ok(solved);
        }
    }

    let mut rng = Rng(seed);
    let worlds: Vec<Game> = (0..deals.max(1)).map(|_| deal(&mut rng)).collect();
    let others = schupfen_of_others(nets, cfg, v, &worlds);
    let start = |w: &Game, i: usize, c: &Choice| -> (Game, Start) {
        let Choice::Move(a) = c else { unreachable!() };
        match a {
            Action::Schupfen(_) => (exchange(w, v.seat, Some(*a), &others[i]), Start::Continue(0)),
            Action::Bomb(..) if v.public.is_bomb_window_seat(v.seat) => (w.clone(), Start::Interrupt(*a)),
            Action::Pass if v.public.is_bomb_window_seat(v.seat) => (w.clone(), Start::Continue(0)),
            _ => (w.clone(), Start::Act(*a)),
        }
    };
    let real_others = real.map(|g| schupfen_of_others(nets, cfg, v, std::slice::from_ref(g)));
    let real_start = |w: &Game, c: &Choice| match (c, &real_others) {
        (Choice::Move(a @ Action::Schupfen(_)), Some(o)) => (exchange(w, v.seat, Some(*a), &o[0]), Start::Continue(0)),
        _ => start(w, 0, c),
    };
    score(nets, cfg, v, &choices, &worlds, real, deadline, &start, &real_start)
}

/// The Tichu (`grand` false) or Grand Tichu call of `v`'s seat: `called` is what it did.
/// A Tichu call is judged against not calling before the first card; a Grand Tichu call
/// on the first eight cards, with the other six and every other hand dealt at random
/// and the Schupfen played by the policy.
#[allow(clippy::too_many_arguments)]
pub fn review_call(
    nets: &Nets, cfg: &Config, v: &View, grand: bool, called: bool, deals: usize, seed: u64,
    deadline: Option<Instant>, deal: &mut dyn FnMut(&mut Rng) -> Game, real: Option<&Game>,
) -> Result<Review, Refusal> {
    let seat = v.seat;
    let mine = 1u8 << seat;
    let p = v.public;
    let open = p.played_by[seat as usize] == 0 && (p.tichu | p.grand) & mine == 0;
    let at_eight = v.hand.count_ones() == 8;
    if !open || grand != at_eight || !matches!(p.pending, Pending::None | Pending::Schupfen(_)) {
        return Err(Refusal::NotReviewed);
    }
    let make = |b: bool| if grand { Choice::Grand(b) } else { Choice::Tichu(b) };
    // The policy's own answer is rank 0.
    let says = if grand { nets.calls_grand(v, cfg.decile) } else { nets.calls_tichu(v, cfg.decile) };
    let rank = |b: bool| usize::from(b != says);
    let choices = vec![(make(called), rank(called)), (make(!called), rank(!called))];

    let mut rng = Rng(seed);
    let worlds: Vec<Game> = if grand {
        (0..deals.max(1)).map(|_| deal_from_eight(v, &mut rng)).collect()
    } else {
        (0..deals.max(1)).map(|_| deal(&mut rng)).collect()
    };
    let others = schupfen_of_others(nets, cfg, v, &worlds);
    let start = |w: &Game, i: usize, c: &Choice| -> (Game, Start) {
        let mut g = w.clone();
        match c {
            Choice::Grand(b) => {
                if *b {
                    g.public.grand |= mine;
                }
                // Everybody's Schupfen by the policy, the reviewed seat's too.
                let g = exchange(&g, seat, None, &others[i]);
                (exchange_mine(nets, cfg, g, seat), Start::Continue(mine))
            }
            Choice::Tichu(b) => {
                if *b {
                    g.public.tichu |= mine;
                }
                if matches!(g.public.pending, Pending::Schupfen(_)) {
                    g = exchange_mine(nets, cfg, exchange(&g, seat, None, &others[i]), seat);
                }
                (g, Start::Continue(mine))
            }
            Choice::Move(_) => unreachable!(),
        }
    };
    // The real deal is known only once all fourteen cards are dealt.
    let real = if grand { None } else { real };
    let real_start = |w: &Game, c: &Choice| {
        let mut g = w.clone();
        if let Choice::Tichu(true) = c {
            g.public.tichu |= mine;
        }
        if matches!(g.public.pending, Pending::Schupfen(_)) {
            let o = schupfen_of_others(nets, cfg, v, std::slice::from_ref(&g));
            g = exchange_mine(nets, cfg, exchange(&g, seat, None, &o[0]), seat);
        }
        (g, Start::Continue(mine))
    };
    score(nets, cfg, v, &choices, &worlds, real, deadline, &start, &real_start)
}

/// The review with two seats left: every choice's exact result (ADR-0056). A best move
/// of `ranked` takes the last place when none of `choices` is one. None past the
/// solver's limit.
fn solve(
    v: &View, choices: &[(Choice, usize)], ranked: &[Action], deadline: Option<Instant>,
) -> Result<Option<Review>, Refusal> {
    let mut choices = choices.to_vec();
    let open = open_round(v);
    let begin = v.public.scores_at_round_start();
    let sign = if v.seat % 2 == 0 { 1 } else { -1 };
    let mut solver = Solver::default();
    if is_solvable(v) {
        let listed: Vec<Action> = choices
            .iter()
            .filter_map(|(c, _)| if let Choice::Move(a) = c { Some(*a) } else { None })
            .chain(ranked.iter().copied())
            .collect();
        let Some(best) = solver.choose(v, listed[0], &listed) else { return Ok(None) };
        if !choices.iter().any(|(c, _)| *c == Choice::Move(best)) {
            let rank = find(ranked, &best).expect("every legal move is ranked");
            if choices.len() > 1 {
                choices.pop();
            }
            choices.push((Choice::Move(best), rank));
        }
    }
    let mut results = Vec::with_capacity(choices.len());
    for (choice, _) in &choices {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Refusal::Timeout);
        }
        let Choice::Move(a) = choice else { unreachable!("calls are not solved") };
        let mut round = open.clone();
        let over = match a {
            _ if round.next_actor().0 == v.seat => round.apply(*a),
            Action::Bomb(..) => round.interrupt(*a),
            _ => false, // no bomb: play goes on
        };
        let rest = if over { Some(0) } else { solver.value(&round) };
        let Some(rest) = rest else { return Ok(None) };
        let s = round.game.public.scores;
        results.push((sign * (s[0] - begin[0] - (s[1] - begin[1]) + rest)) as f64);
    }
    let candidates: Vec<Scored> = choices
        .iter()
        .zip(&results)
        .map(|((choice, rank), x)| {
            let (lead, t) = paired(&[*x], &results[..1]);
            let wins = f64::from(u8::from(*x > results[0]));
            Scored { choice: *choice, policy_rank: *rank, mean: *x, lead, t, wins, real: Some(*x) }
        })
        .collect();
    let best = (0..candidates.len()).fold(0, |b, i| if results[i] > results[b] { i } else { b });
    let mut holds = [[0f32; 56]; 4];
    for (seat, hand) in open.game.hands.iter().enumerate().filter(|(s, _)| *s != v.seat as usize) {
        iter(*hand).for_each(|card| holds[seat][card as usize] = 1.0);
    }
    Ok(Some(Review { candidates, played: 0, best, deals: 1, exact: true, holds }))
}

/// Plays every choice out in every world (and once in the real deal) and compares.
#[allow(clippy::too_many_arguments)]
fn score(
    nets: &Nets, cfg: &Config, v: &View, choices: &[(Choice, usize)], worlds: &[Game], real: Option<&Game>,
    deadline: Option<Instant>, start: &dyn Fn(&Game, usize, &Choice) -> (Game, Start),
    real_start: &dyn Fn(&Game, &Choice) -> (Game, Start),
) -> Result<Review, Refusal> {
    let mut holds = [[0f32; 56]; 4];
    for w in worlds {
        for (seat, hand) in w.hands.iter().enumerate().filter(|(s, _)| *s != v.seat as usize) {
            for card in iter(*hand) {
                holds[seat][card as usize] += 1.0 / worlds.len() as f32;
            }
        }
    }
    let starts: Vec<(Game, Start)> = choices
        .iter()
        .flat_map(|(c, _)| worlds.iter().enumerate().map(move |(i, w)| start(w, i, c)))
        .collect();
    let values = play_out_starts(nets, cfg, v.seat, starts, worlds.len(), deadline).ok_or(Refusal::Timeout)?;
    let real = match real {
        Some(game) => {
            let starts = choices.iter().map(|(c, _)| real_start(game, c)).collect();
            Some(play_out_starts(nets, cfg, v.seat, starts, 1, deadline).ok_or(Refusal::Timeout)?)
        }
        None => None,
    };

    // play_out reports match scores; the round's result leaves out where the round began.
    let begin = v.public.scores_at_round_start();
    let team = v.seat as usize % 2;
    let offset = (begin[team] - begin[1 - team]) as f64;
    let candidates: Vec<Scored> = choices
        .iter()
        .enumerate()
        .map(|(c, (choice, rank))| {
            let (lead, t) = paired(&values[c], &values[0]);
            let wins = values[c].iter().zip(&values[0]).filter(|(a, b)| a > b).count() as f64
                / values[0].len() as f64;
            Scored {
                choice: *choice,
                policy_rank: *rank,
                mean: values[c].iter().sum::<f64>() / values[c].len() as f64 - offset,
                lead,
                t,
                wins,
                real: real.as_ref().map(|r| r[c][0] - offset),
            }
        })
        .collect();
    let best = (0..candidates.len())
        .max_by(|a, b| candidates[*a].mean.total_cmp(&candidates[*b].mean).then(b.cmp(a)))
        .unwrap_or(0);
    Ok(Review { candidates, played: 0, best, deals: worlds.len(), exact: false, holds })
}

/// Per world, the Schupfen the policy makes for every seat but `v`'s (empty when the
/// world is past the Schupfen).
fn schupfen_of_others(nets: &Nets, cfg: &Config, v: &View, worlds: &[Game]) -> Vec<[Option<[u8; 3]>; 4]> {
    worlds
        .iter()
        .map(|w| {
            let Pending::Schupfen(done) = w.public.pending else { return [None; 4] };
            let mut out = [None; 4];
            for s in (0..4u8).filter(|s| *s != v.seat) {
                out[s as usize] = Some(if done[s as usize][0] != NO_CARD {
                    done[s as usize]
                } else {
                    match nets.act(&w.view(s), cfg.decile, None) {
                        Some(Action::Schupfen(c)) => c,
                        _ => unreachable!("a Schupfen answer"),
                    }
                });
            }
            out
        })
        .collect()
}

/// The world after the Schupfen: the others pass `others`, the reviewed seat `mine`
/// (None: left open for `exchange_mine`).
fn exchange(w: &Game, seat: u8, mine: Option<Action>, others: &[Option<[u8; 3]>; 4]) -> Game {
    let mut g = w.clone();
    let Pending::Schupfen(_) = g.public.pending else { return g };
    let mut pass = *others;
    if let Some(Action::Schupfen(c)) = mine {
        pass[seat as usize] = Some(c);
    }
    if pass.iter().any(Option::is_none) {
        // Record what is known; the reviewed seat's pass comes later.
        if let Pending::Schupfen(done) = &mut g.public.pending {
            for (s, p) in pass.iter().enumerate() {
                if let Some(p) = p {
                    done[s] = *p;
                }
            }
        }
        return g;
    }
    while let Pending::Schupfen(_) = g.public.pending {
        let s = g.public.current as usize;
        g.step(Action::Schupfen(pass[s].expect("a pass per seat")));
    }
    g
}

/// The reviewed seat's Schupfen by the policy, if it is still open.
fn exchange_mine(nets: &Nets, cfg: &Config, g: Game, seat: u8) -> Game {
    let Pending::Schupfen(done) = g.public.pending else { return g };
    let mine = match nets.act(&g.view(seat), cfg.decile, None) {
        Some(Action::Schupfen(c)) => c,
        _ => unreachable!("a Schupfen answer"),
    };
    let mut pass = done.map(Some);
    pass[seat as usize] = Some(mine);
    let mut g = g;
    while let Pending::Schupfen(_) = g.public.pending {
        let s = g.public.current as usize;
        g.step(Action::Schupfen(pass[s].expect("a pass per seat")));
    }
    g
}

/// A full deal around the reviewed seat's first eight cards, at the Schupfen.
fn deal_from_eight(v: &View, rng: &mut Rng) -> Game {
    let mut rest: Vec<u8> = iter(ALL_CARDS & !v.hand).collect();
    rng.shuffle(&mut rest);
    let mut hands = [0 as Cards; 4];
    hands[v.seat as usize] = v.hand;
    let mut it = rest.into_iter();
    for hand in &mut hands {
        let want = 14 - hand.count_ones() as usize;
        for c in it.by_ref().take(want) {
            *hand |= 1 << c;
        }
    }
    Game::at_schupfen(hands, v.public.scores, v.public.grand)
}

fn is_schupfen_of(v: &View, a: &Action) -> bool {
    let Action::Schupfen(c) = a else { return false };
    matches!(v.public.pending, Pending::Schupfen(_))
        && c.iter().all(|c| *c < 56 && v.hand >> c & 1 == 1)
        && c[0] != c[1] && c[1] != c[2] && c[0] != c[2]
}

/// Whether the Decision of `v`'s seat is reviewed: an on-turn play with a choice, the
/// Mahjong Wish, the Dragon gift, an out-of-turn bomb or the Schupfen.
pub fn is_reviewed(v: &View) -> bool {
    let p = v.public;
    match p.pending {
        Pending::Wish(_) | Pending::Dragon { .. } => true,
        Pending::Schupfen(_) => v.hand.count_ones() == 14,
        Pending::None if p.is_bomb_window_seat(v.seat) => {
            let mut plays = Vec::new();
            v.legal_plays(&mut plays);
            !plays.is_empty()
        }
        Pending::None => is_searched(v),
    }
}

/// The legal move that is `played`: the same cards in the same kind of combination.
/// Where the Phoenix makes that ambiguous, the exact combination wins.
fn find(ranked: &[Action], played: &Action) -> Option<usize> {
    if let Some(i) = ranked.iter().position(|a| a == played) {
        return Some(i);
    }
    let p = match played {
        Action::Play(p) | Action::Bomb(_, p) => p,
        _ => return None,
    };
    ranked.iter().position(|a| match a {
        Action::Play(c) | Action::Bomb(_, c) => {
            c.kind == p.kind && c.cards == p.cards && (c.kind != Kind::Straight || p.aux == 0 || c.aux == p.aux)
        }
        _ => false,
    })
}

/// Mean of `a - b` and its t-statistic (infinite when the differences do not vary).
fn paired(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len() as f64;
    let mean = a.iter().zip(b).map(|(a, b)| a - b).sum::<f64>() / n;
    if a.len() < 2 {
        return (mean, if mean == 0.0 { 0.0 } else { f64::INFINITY * mean.signum() });
    }
    let square = a.iter().zip(b).map(|(a, b)| (a - b - mean).powi(2)).sum::<f64>();
    let se = (square / (n - 1.0)).sqrt() / n.sqrt();
    match se > 0.0 {
        true => (mean, mean / se),
        false if mean == 0.0 => (mean, 0.0),
        false => (mean, f64::INFINITY * mean.signum()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{Cards, Combo};
    use crate::engine::Round;
    use crate::net::Weights;
    use crate::search::sample_world;

    /// A round played by random nets up to the first reviewed Decision.
    fn first_reviewed(nets: &Nets, seed: u64) -> Round {
        let mut rng = Rng(seed);
        let mut cards: Vec<u8> = (0..56).collect();
        rng.shuffle(&mut cards);
        let mut hands = [0 as Cards; 4];
        for (i, c) in cards.iter().enumerate() {
            hands[i / 14] |= 1 << c;
        }
        let mut round = Round::new(Game::at_schupfen(hands, [0, 0], 0));
        loop {
            let (actor, _) = round.next_actor();
            let game = round.game.clone();
            let v = game.view(actor);
            if is_searched(&v) && v.public.played() != 0 {
                return round;
            }
            let action = nets.act(&v, 9, None).expect("a legal move");
            assert!(!round.apply(action), "the round ended before a reviewed Decision");
        }
    }

    #[test]
    fn reviews_a_decision() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        let mut round = first_reviewed(&nets, 11);
        // A match score before the round must not show in the round's result.
        round.game.public.scores = [round.game.public.scores[0] + 300, round.game.public.scores[1] + 100];
        let v = round.game.view(round.next_actor().0);
        let mut ranked = Vec::new();
        nets.act(&v, 9, Some(&mut ranked));
        assert!(ranked.len() > 1);
        let played = *ranked.last().unwrap();
        let run = |seed| {
            review(&nets, &cfg, &v, played, &ranked, 3, 16, seed, None, &mut |rng| sample_world(&v, rng), Some(&round.game))
                .unwrap()
        };
        let r = run(5);
        assert_eq!(r.deals, 16);
        assert_eq!(r.candidates[0].choice, Choice::Move(played));
        assert_eq!(r.candidates[0].policy_rank, ranked.len() - 1);
        assert_eq!(r.candidates.len(), ranked.len().min(4));
        assert_eq!(r.candidates[1].policy_rank, 0);
        assert_eq!((r.candidates[0].lead, r.candidates[0].wins), (0.0, 0.0));
        assert!(r.candidates.iter().all(|c| c.real.is_some()));
        // A round moves at most 400 + 200 + 100 points for one side (calls, double win, cards).
        assert!(r.candidates.iter().all(|c| c.mean.abs() <= 1000.0 && c.real.unwrap().abs() <= 1000.0));
        let best = &r.candidates[r.best];
        assert!(r.candidates.iter().all(|c| c.mean <= best.mean));
        assert_eq!(r.points_lost(), best.mean - r.candidates[0].mean);
        // The same seed imagines the same deals.
        let again = run(5);
        assert!(r.candidates.iter().zip(&again.candidates).all(|(a, b)| a.mean == b.mean));
    }

    #[test]
    fn reviews_the_wish_and_the_dragon() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        let (mut wish, mut dragon) = (false, false);
        for seed in 0..400u64 {
            let mut rng = Rng(seed);
            let mut cards: Vec<u8> = (0..56).collect();
            rng.shuffle(&mut cards);
            let mut hands = [0 as Cards; 4];
            for (i, c) in cards.iter().enumerate() {
                hands[i / 14] |= 1 << c;
            }
            let mut round = Round::new(Game::at_schupfen(hands, [0, 0], 0));
            loop {
                let (actor, _) = round.next_actor();
                let game = round.game.clone();
                let v = game.view(actor);
                let kind = match v.public.pending {
                    Pending::Wish(_) if !wish => Some(14),
                    Pending::Dragon { .. } if !dragon => Some(2),
                    _ => None,
                };
                if let Some(options) = kind {
                    let mut ranked = Vec::new();
                    nets.act(&v, 9, Some(&mut ranked));
                    assert_eq!(ranked.len(), options);
                    let played = ranked[options - 1];
                    let r = review(&nets, &cfg, &v, played, &ranked, 3, 8, 1, None, &mut |rng| sample_world(&v, rng), Some(&round.game))
                        .unwrap();
                    assert_eq!(r.candidates[0].choice, Choice::Move(played));
                    assert_eq!(r.candidates.len(), options.min(4));
                    // Every card the seat cannot see is somewhere in every deal.
                    let unseen = !(v.hand | v.public.played()) & crate::cards::ALL_CARDS;
                    for card in iter(unseen) {
                        let total: f32 = (0..4).map(|s| r.holds[s][card as usize]).sum();
                        assert!((total - 1.0).abs() < 1e-4, "card {card}: {total}");
                    }
                    assert!(r.holds[v.seat as usize].iter().all(|p| *p == 0.0));
                    if options == 14 { wish = true } else { dragon = true }
                }
                let action = nets.act(&v, 9, None).expect("a legal move");
                if round.apply(action) {
                    break;
                }
            }
            if wish && dragon {
                return;
            }
        }
        panic!("no Wish or no Dragon gift in 400 random rounds (wish {wish}, dragon {dragon})");
    }

    fn dealt(seed: u64) -> [Cards; 4] {
        let mut rng = Rng(seed);
        let mut cards: Vec<u8> = (0..56).collect();
        rng.shuffle(&mut cards);
        let mut hands = [0 as Cards; 4];
        for (i, c) in cards.iter().enumerate() {
            hands[i / 14] |= 1 << c;
        }
        hands
    }

    #[test]
    fn reviews_the_schupfen() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        let game = Game::at_schupfen(dealt(3), [0, 0], 0);
        let v = game.view(0);
        assert!(is_reviewed(&v));
        let ranked = nets.schupfen_options(&v, 9);
        assert_eq!(ranked.len(), 4);
        // A pass the policy would not make: the three lowest cards.
        let low: Vec<u8> = iter(v.hand).take(3).collect();
        let played = Action::Schupfen([low[0], low[1], low[2]]);
        let r = review(&nets, &cfg, &v, played, &ranked, 3, 8, 1, None, &mut |rng| sample_world(&v, rng), Some(&game))
            .unwrap();
        assert_eq!(r.candidates[0].choice, Choice::Move(played));
        assert!(r.candidates.iter().all(|c| c.real.is_some() && c.mean.abs() <= 1000.0));
        // Cards it does not hold are not a Schupfen.
        let foreign: Vec<u8> = iter(!v.hand & ALL_CARDS).take(3).collect();
        let bad = Action::Schupfen([foreign[0], foreign[1], foreign[2]]);
        let e = review(&nets, &cfg, &v, bad, &ranked, 3, 4, 1, None, &mut |rng| sample_world(&v, rng), None);
        assert_eq!(e.unwrap_err(), Refusal::NotLegal);
    }

    #[test]
    fn reviews_calls() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        // Tichu at the Schupfen, called and not.
        let game = Game::at_schupfen(dealt(5), [0, 0], 0);
        let v = game.view(1);
        for called in [true, false] {
            let r = review_call(&nets, &cfg, &v, false, called, 8, 2, None, &mut |rng| sample_world(&v, rng), Some(&game))
                .unwrap();
            assert_eq!(r.candidates.len(), 2);
            assert_eq!(r.candidates[0].choice, Choice::Tichu(called));
            assert_eq!(r.candidates[1].choice, Choice::Tichu(!called));
            assert_eq!(r.candidates.iter().map(|c| c.policy_rank).sum::<usize>(), 1);
            assert!(r.candidates.iter().all(|c| c.real.is_some()));
        }
        // A Tichu call is worth 100 either way: the two can differ by up to 200 a deal.
        // Grand Tichu on eight cards.
        let mut eight = game.clone();
        let hand: Vec<u8> = iter(eight.hands[2]).take(8).collect();
        eight.hands[2] = hand.iter().fold(0, |m, c| m | 1 << c);
        eight.public.hand_sizes = [8; 4];
        let v8 = eight.view(2);
        let r = review_call(&nets, &cfg, &v8, true, true, 8, 2, None, &mut |rng| sample_world(&v, rng), None).unwrap();
        assert_eq!(r.candidates[0].choice, Choice::Grand(true));
        assert!(r.candidates.iter().all(|c| c.real.is_none()));
        // Not with fourteen cards, and not as a Tichu.
        assert_eq!(
            review_call(&nets, &cfg, &v8, false, true, 4, 2, None, &mut |rng| sample_world(&v, rng), None).unwrap_err(),
            Refusal::NotReviewed
        );
        assert_eq!(
            review_call(&nets, &cfg, &v, true, true, 4, 2, None, &mut |rng| sample_world(&v, rng), None).unwrap_err(),
            Refusal::NotReviewed
        );
    }

    #[test]
    fn reviews_an_out_of_turn_bomb() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        // Play random rounds until a seat that is not to act holds a bomb over the top.
        for seed in 0..600u64 {
            let mut round = Round::new(Game::at_schupfen(dealt(seed), [0, 0], 0));
            loop {
                let (actor, _) = round.next_actor();
                let game = round.game.clone();
                for s in (0..4u8).filter(|s| *s != game.public.current) {
                    let v = game.view(s);
                    if game.public.pending != Pending::None || !is_reviewed(&v) {
                        continue;
                    }
                    let mut ranked = Vec::new();
                    nets.act(&v, 9, Some(&mut ranked));
                    let bomb = *ranked.iter().find(|a| matches!(a, Action::Bomb(..))).unwrap();
                    assert!(ranked.contains(&Action::Pass));
                    let r = review(&nets, &cfg, &v, bomb, &ranked, 3, 8, 1, None, &mut |rng| sample_world(&v, rng), Some(&game))
                        .unwrap();
                    assert_eq!(r.candidates[0].choice, Choice::Move(bomb));
                    assert!(r.candidates.iter().any(|c| c.choice == Choice::Move(Action::Pass)));
                    assert!(r.candidates.iter().all(|c| c.real.is_some() && c.mean.abs() <= 1000.0));
                    return;
                }
                let v = game.view(actor);
                let action = nets.act(&v, 9, None).expect("a legal move");
                if round.apply(action) {
                    break;
                }
            }
        }
        panic!("no out-of-turn bomb in 600 random rounds");
    }

    #[test]
    fn refuses_what_it_does_not_review() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        let round = first_reviewed(&nets, 11);
        let v = round.game.view(round.next_actor().0);
        let mut ranked = Vec::new();
        nets.act(&v, 9, Some(&mut ranked));
        let legal: Cards = ranked.iter().map(|a| if let Action::Play(c) = a { c.cards } else { 0 }).fold(0, |m, c| m | c);
        let not_held = (0..56u8).find(|c| v.hand >> c & 1 == 0 && legal >> c & 1 == 0).unwrap();
        let illegal = Action::Play(Combo::single(not_held));
        let r = review(&nets, &cfg, &v, illegal, &ranked, 3, 4, 1, None, &mut |rng| sample_world(&v, rng), None);
        assert_eq!(r.unwrap_err(), Refusal::NotLegal);
        // Nor is a seat with nothing to choose: after the Schupfen, with no bomb, out of turn.
    }

    #[test]
    fn paired_differences() {
        let (m, t) = paired(&[10.0, 20.0, 30.0], &[0.0, 10.0, 20.0]);
        assert_eq!((m, t), (10.0, f64::INFINITY));
        let (m, t) = paired(&[1.0, 2.0], &[1.0, 2.0]);
        assert_eq!((m, t), (0.0, 0.0));
        let (m, t) = paired(&[0.0, 20.0, 10.0, 30.0], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(m, 15.0);
        assert!((t - 15.0 / (166.666_666_666_666_66f64.sqrt() / 2.0)).abs() < 1e-9);
        let (m, t) = paired(&[-5.0], &[0.0]);
        assert_eq!((m, t), (-5.0, f64::NEG_INFINITY));
    }

    /// The ending of a real Game Review: 2 or 3 on lead, partner out first with a Grand
    /// Tichu, one opponent left. Every lead loses to best play, so none is a mistake.
    fn two_or_three() -> Game {
        let set = |cards: &[(u8, u8)]| cards.iter().fold(0, |m: Cards, (r, s)| m | 1 << (s * 13 + r - 2));
        let me = set(&[(2, 0), (3, 1), (7, 0), (7, 1), (7, 3), (8, 0), (8, 2), (11, 1), (11, 2), (12, 3)]);
        let kite = set(&[(2, 1), (2, 3), (4, 0), (4, 3), (8, 1), (9, 3), (10, 1), (10, 3), (13, 1), (13, 3)]);
        let mut p = crate::engine::Public::new(0, [10, 10, 0, 0], [40, 420], Pending::None);
        p.round_points = [20, 40, 20, -20];
        p.out_order.push(2);
        p.out_order.push(3);
        p.grand = 1 << 2;
        p.played_by[2] = ALL_CARDS & !me & !kite;
        Game { hands: [me, kite, 0, 0], public: p, received: [[NO_CARD; 3]; 4] }
    }

    #[test]
    fn an_ending_with_two_seats_left_is_solved() {
        let game = two_or_three();
        // Whatever the net likes: the verdict is not its business.
        for seed in 0..4 {
            let nets = Nets::load(&Weights::random(seed)).unwrap();
            let v = game.view(0);
            let mut ranked = Vec::new();
            nets.act(&v, 9, Some(&mut ranked));
            for card in [0, 14] {
                let played = Action::Play(Combo::single(card));
                let r = review(&nets, &Config::default(), &v, played, &ranked, 3, 64, 1, None, &mut |rng| sample_world(&v, rng), None)
                    .unwrap();
                assert!(r.exact);
                assert_eq!((r.best, r.points_lost()), (0, 0.0));
                assert!(r.candidates.iter().all(|c| c.mean == 180.0 && c.real == Some(180.0)));
            }
        }
    }

    /// Endings reached by random nets: no result beats the best one, the best move is
    /// always listed, and a move's result does not depend on what it is compared with.
    #[test]
    fn solved_reviews_agree_with_every_move() {
        let nets = Nets::load(&Weights::random(7)).unwrap();
        let cfg = Config::default();
        let (mut seen, mut lost, mut bombs) = (0, 0, 0);
        for seed in 0..400u64 {
            let mut round = Round::new(Game::at_schupfen(dealt(seed), [100, 0], 0));
            loop {
                let game = round.game.clone();
                for s in 0..4u8 {
                    let v = game.view(s);
                    let small = v.public.hand_sizes.iter().sum::<u8>() <= 9;
                    if !small || !is_open(&v) || !is_reviewed(&v) {
                        continue;
                    }
                    let mut ranked = Vec::new();
                    nets.act(&v, 9, Some(&mut ranked));
                    let run = |a: Action, n| {
                        review(&nets, &cfg, &v, a, &ranked, n, 4, 1, None, &mut |rng| sample_world(&v, rng), None).unwrap()
                    };
                    let played = *ranked.last().unwrap();
                    let few = run(played, 1);
                    let all = run(played, ranked.len());
                    assert_eq!(all.candidates.len(), ranked.len());
                    assert!(few.exact && few.candidates[0].choice == Choice::Move(played));
                    if is_solvable(&v) {
                        assert_eq!(few.points_lost(), all.points_lost());
                    } else {
                        bombs += 1;
                    }
                    // Alone, a move is worth what it is worth next to the others.
                    for c in &all.candidates {
                        let Choice::Move(a) = c.choice else { unreachable!() };
                        assert_eq!(run(a, 0).candidates[0].mean, c.mean);
                    }
                    seen += 1;
                    lost += usize::from(all.points_lost() > 0.0);
                }
                let action = nets.act(&game.view(round.next_actor().0), 9, None).expect("a legal move");
                if round.apply(action) {
                    break;
                }
            }
        }
        assert!(seen > 100 && lost > 10, "seen {seen}, lost {lost}, bombs {bombs}");
    }

    #[test]
    fn finds_the_played_move() {
        let single = |card| Action::Play(Combo::single(card));
        let ranked = [single(3), Action::Pass, single(7)];
        assert_eq!(find(&ranked, &single(7)), Some(2));
        assert_eq!(find(&ranked, &Action::Pass), Some(1));
        assert_eq!(find(&ranked, &single(9)), None);
        // A Phoenix single played onto a single is ranked by what it beats.
        let phoenix = Combo::single(crate::cards::PHOENIX);
        let onto = Action::Play(Combo { rank: 21, aux: 1, ..phoenix });
        assert_eq!(find(&[Action::Pass, onto], &Action::Play(phoenix)), Some(1));
    }
}
