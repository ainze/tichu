//! How well an imagined deal explains what the other seats did so far (test code for
//! docs/notes/2026-12-14-belief-weighted-deals.md).

use crate::bot::{Nets, Question};
use crate::cards::Cards;
use crate::engine::{Action, Game, Pending, Public, View};
use crate::features::featurize;
use crate::kernels::MAX_BATCH;
use crate::net::{Query, Scratch, SparseInput};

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

/// `[world][softness]`: log weight of each deal, from every move in `log` that `seat`
/// did not make itself. Minus infinity when a move was illegal in that deal.
pub fn log_weights(
    nets: &Nets, log: &[Event], seat: u8, worlds: &[Game], decile: usize, softness: &[f64],
) -> Vec<Vec<f64>> {
    let mut weights = vec![vec![0.0; softness.len()]; worlds.len()];
    let mut asked: Vec<Question> = (0..MAX_BATCH).map(|_| Question::default()).collect();
    let mut inputs: Vec<SparseInput> = vec![SparseInput::default(); MAX_BATCH];
    let (mut out, mut s) = (Vec::new(), Scratch::default());
    let add = |w: &mut Vec<f64>, p: f64, options: f64| {
        let l = if p < 0.0 { f64::NEG_INFINITY } else { ((1.0 - FLOOR) * p + FLOOR / options).ln() };
        w.iter_mut().zip(softness).for_each(|(w, soft)| *w += soft * l);
    };
    for e in log.iter().filter(|e| e.before.current != seat) {
        debug_assert!(e.before.pending == Pending::None);
        let actor = e.before.current;
        for (worlds, weights) in worlds.chunks(MAX_BATCH).zip(weights.chunks_mut(MAX_BATCH)) {
            // Deals already ruled out cost nothing more.
            let live: Vec<usize> =
                (0..worlds.len()).filter(|i| weights[*i][0] > f64::NEG_INFINITY).collect();
            let mut rows = Vec::new();
            for i in &live {
                let v = past_view(&worlds[*i], &e.before, actor);
                match asked[*i].ask(&v) {
                    None => rows.push(*i),
                    Some(only) if only == Some(e.action) => {}
                    Some(_) => add(&mut weights[*i], -1.0, 1.0),
                }
            }
            if !rows.is_empty() {
                let queries: Vec<Query> = rows.iter().map(|i| asked[*i].query()).collect();
                nets.fast.logits(&queries, decile, &mut out, &mut s);
                let mut at = 0;
                for i in &rows {
                    let n = asked[*i].options();
                    let p = asked[*i].probability(&e.action, &out[at..at + n]);
                    at += n;
                    add(&mut weights[*i], p, n as f64);
                }
            }
            if let Some(called) = e.called {
                for i in &live {
                    featurize(&past_view(&worlds[*i], &e.before, actor), actor, &mut inputs[*i]);
                }
                let rows: Vec<&SparseInput> = live.iter().map(|i| &inputs[*i]).collect();
                if !rows.is_empty() {
                    nets.tichu.logits(&rows, decile, &mut out, &mut s);
                    for (i, l) in live.iter().zip(out.chunks_exact(2)) {
                        let yes = 1.0 / (1.0 + (l[0] as f64 - l[1] as f64).exp());
                        add(&mut weights[*i], if called { yes } else { 1.0 - yes }, 2.0);
                    }
                }
            }
        }
    }
    weights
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
