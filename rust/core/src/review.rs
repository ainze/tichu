//! Game Review: how many points a move cost, judged from what its seat could see.
//!
//! The move played and the policy's next choices are played to the end of the round
//! in the same imagined deals, exactly as the Value Search does (ADR-0049), but every
//! candidate runs through every deal and all the numbers come back. Each candidate
//! can also be played once in the real deal, which says whether the result was luck.

use crate::bot::Nets;
use crate::cards::Kind;
use crate::cards::iter;
use crate::engine::{Action, Game, Pending, View};
use crate::search::{is_searched, play_out, Config, Rng};
use std::time::Instant;

/// One scored move. Points are the round's result: the reviewed seat's team minus the
/// other team's, over the whole round (tricks already taken included), Tichu bonuses
/// and double wins included; the match score before the round is left out.
#[derive(Clone, Debug)]
pub struct Scored {
    pub action: Action,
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

/// The Decision of `v`'s seat, where `played` was played. `ranked` is every legal move,
/// the policy's best first; the `alternatives` best of them are scored next to the
/// played move in `deals` deals made by `deal`. `real` is the true deal, if known.
#[allow(clippy::too_many_arguments)]
pub fn review(
    nets: &Nets, cfg: &Config, v: &View, played: Action, ranked: &[Action], alternatives: usize,
    deals: usize, seed: u64, deadline: Option<Instant>, deal: &mut dyn FnMut(&mut Rng) -> Game,
    real: Option<&Game>,
) -> Result<Review, Refusal> {
    if !is_reviewed(v) {
        return Err(Refusal::NotReviewed);
    }
    let rank_of_played = find(ranked, &played).ok_or(Refusal::NotLegal)?;
    // The played move first, then the policy's best that are not it.
    let mut ranks = vec![rank_of_played];
    ranks.extend((0..ranked.len()).filter(|r| *r != rank_of_played).take(alternatives));
    let moves: Vec<Action> = ranks.iter().map(|r| ranked[*r]).collect();

    let mut rng = Rng(seed);
    let worlds: Vec<Game> = (0..deals.max(1)).map(|_| deal(&mut rng)).collect();
    let mut holds = [[0f32; 56]; 4];
    for w in &worlds {
        for (seat, hand) in w.hands.iter().enumerate().filter(|(s, _)| *s != v.seat as usize) {
            for card in iter(*hand) {
                holds[seat][card as usize] += 1.0 / worlds.len() as f32;
            }
        }
    }
    let values = play_out(nets, cfg, v.seat, &moves, &worlds, deadline).ok_or(Refusal::Timeout)?;
    let real = match real {
        Some(game) => {
            let r = play_out(nets, cfg, v.seat, &moves, std::slice::from_ref(game), deadline);
            Some(r.ok_or(Refusal::Timeout)?)
        }
        None => None,
    };

    // play_out reports match scores; the round's result leaves out where the round began.
    let start = v.public.scores_at_round_start();
    let team = v.seat as usize % 2;
    let offset = (start[team] - start[1 - team]) as f64;
    let candidates: Vec<Scored> = ranks
        .iter()
        .enumerate()
        .map(|(c, rank)| {
            let (lead, t) = paired(&values[c], &values[0]);
            let wins = values[c].iter().zip(&values[0]).filter(|(a, b)| a > b).count() as f64
                / values[0].len() as f64;
            Scored {
                action: moves[c],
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
    Ok(Review { candidates, played: 0, best, deals: worlds.len(), holds })
}

/// Whether the Decision of `v`'s seat is reviewed: an on-turn play with a choice,
/// the Mahjong Wish or the Dragon gift.
pub fn is_reviewed(v: &View) -> bool {
    match v.public.pending {
        Pending::Wish(_) | Pending::Dragon { .. } => true,
        _ => is_searched(v),
    }
}

/// The legal move that is `played`: the same cards in the same kind of combination.
/// Where the Phoenix makes that ambiguous, the exact combination wins.
fn find(ranked: &[Action], played: &Action) -> Option<usize> {
    if let Some(i) = ranked.iter().position(|a| a == played) {
        return Some(i);
    }
    let Action::Play(p) = played else { return None };
    ranked.iter().position(|a| match a {
        Action::Play(c) => {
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
        assert_eq!(r.candidates[0].action, played);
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
                    assert_eq!(r.candidates[0].action, played);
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
        // A Schupfen Decision is not reviewed.
        let start = Game::at_schupfen(round.game.hands, [0, 0], 0);
        let v = start.view(0);
        let r = review(&nets, &cfg, &v, Action::Pass, &ranked, 3, 4, 1, None, &mut |rng| sample_world(&v, rng), None);
        assert_eq!(r.unwrap_err(), Refusal::NotReviewed);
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
