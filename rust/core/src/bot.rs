//! The nets behind one answer: Master's move, calls, and the ranking search starts
//! from. A port of `tichu_inference.ml_agent`.

use crate::actions::{play_index, ACTION_SPACE_VERSION, PASS_INDEX};
use crate::cards::{iter, resolution_cost, Cards, Combo, NO_CARD};
use crate::engine::{Action, Pending, View};
use crate::features::{featurize, FEATURES, FEATURIZER_VERSION};
use crate::net::{Head, Policy, Query, Scratch, SmallNet, SparseInput, Weights};
use std::cmp::Ordering;

pub struct Nets {
    pub policy: Policy,
    /// The int8 copy, for play-outs only.
    pub fast: Policy,
    schupfen: SmallNet,
    pub tichu: SmallNet,
    grand: SmallNet,
}

impl Nets {
    pub fn load(w: &Weights) -> Result<Self, String> {
        let stamps = [
            ("featurizer_version", FEATURIZER_VERSION),
            ("action_space_version", ACTION_SPACE_VERSION),
            ("use_legal_mask", "1"),
        ];
        for (key, expected) in stamps {
            let found = w.metadata.get(key).map(String::as_str);
            if found != Some(expected) {
                return Err(format!("the weights have {key} {found:?}, this service needs {expected}"));
            }
        }
        let policy = Policy::load(w, false)?;
        Ok(Nets {
            fast: Policy::compressed(w, &policy)?,
            policy,
            schupfen: SmallNet::load(w, "schupfen")?,
            tichu: SmallNet::load(w, "tichu")?,
            grand: SmallNet::load(w, "grand")?,
        })
    }

    /// The best move, with every legal play ranked if `ranked` is given.
    /// None when there is no legal move.
    pub fn act(&self, v: &View, decile: usize, ranked: Option<&mut Vec<Action>>) -> Option<Action> {
        let (mut q, mut out, mut s) = (Question::default(), Vec::new(), Scratch::default());
        if let Pending::Schupfen(_) = v.public.pending {
            return self.schupfen(v, decile);
        }
        if let Some(only) = q.ask(v) {
            return only;
        }
        self.policy.logits(&[q.query()], decile, &mut out, &mut s);
        assert!(out.iter().all(|x| x.is_finite()), "non-finite logits");
        if let Some(r) = ranked {
            *r = q.ranked(v, &out);
        }
        Some(q.best(v, &out))
    }

    fn schupfen(&self, v: &View, decile: usize) -> Option<Action> {
        if v.hand.count_ones() < 3 {
            return None;
        }
        Some(schupfen_from_logits(v.hand, &self.small(&self.schupfen, v, v.seat, decile)))
    }

    /// Schupfen options, the policy's own first: the greedy pass, then for each
    /// receiver the pass with that card swapped for its next best.
    pub fn schupfen_options(&self, v: &View, decile: usize) -> Vec<Action> {
        if v.hand.count_ones() < 3 {
            return Vec::new();
        }
        let logits = self.small(&self.schupfen, v, v.seat, decile);
        let Action::Schupfen(best) = schupfen_from_logits(v.hand, &logits) else { unreachable!() };
        let mut out = vec![Action::Schupfen(best)];
        for slot in 0..3 {
            let others = best.iter().enumerate().filter(|(i, _)| *i != slot).fold(0 as Cards, |m, (_, c)| m | 1 << c);
            let next = iter(v.hand & !others & !(1 << best[slot]))
                .max_by(|a, b| logits[slot * 56 + *a as usize].total_cmp(&logits[slot * 56 + *b as usize]));
            if let Some(card) = next {
                let mut pass = best;
                pass[slot] = card;
                out.push(Action::Schupfen(pass));
            }
        }
        out
    }

    pub fn calls_tichu(&self, v: &View, decile: usize) -> bool {
        is_call(&self.small(&self.tichu, v, v.public.current, decile))
    }

    /// Never on top of the partner's Grand Tichu.
    pub fn calls_grand(&self, v: &View, decile: usize) -> bool {
        v.public.grand >> ((v.seat + 2) % 4) & 1 == 0
            && is_call(&self.small(&self.grand, v, v.seat, decile))
    }

    fn small(&self, net: &SmallNet, v: &View, to_act: u8, decile: usize) -> Vec<f32> {
        let (mut x, mut out) = (SparseInput::default(), Vec::new());
        featurize(v, to_act, &mut x);
        net.logits(&[&x], decile, &mut out, &mut Scratch::default());
        assert!(out.iter().all(|x| x.is_finite()), "non-finite logits");
        out
    }
}

/// Greedy Schupfen from the three 56-wide heads (next, partner, previous):
/// the best card per receiver, without using a card twice.
pub fn schupfen_from_logits(hand: Cards, logits: &[f32]) -> Action {
    let mut left = hand;
    let pass = [0, 1, 2].map(|slot| {
        let card = iter(left)
            .max_by(|a, b| logits[slot * 56 + *a as usize].total_cmp(&logits[slot * 56 + *b as usize]))
            .unwrap_or(NO_CARD);
        left &= !(1 << card);
        card
    });
    Action::Schupfen(pass)
}

/// `logits` is [skip, call].
pub fn is_call(logits: &[f32]) -> bool {
    logits[1] >= logits[0]
}

/// One Decision put to the policy: the options, and the net input and logits that
/// choose between them.
#[derive(Default)]
pub struct Question {
    pub input: SparseInput,
    head: Option<Head>,
    /// The logits to read: for a play, sorted and without repeats.
    wanted: Vec<u16>,
    plays: Vec<Combo>,
}

impl Question {
    /// Prepare the Decision of `v`'s seat. Returns the answer when there is nothing
    /// to choose (Some(None) = no legal move at all).
    pub fn ask(&mut self, v: &View) -> Option<Option<Action>> {
        self.wanted.clear();
        let options = match v.public.pending {
            Pending::None => {
                let pass = v.legal_plays(&mut self.plays);
                if self.plays.is_empty() {
                    return Some(pass.then_some(Action::Pass));
                }
                if self.plays.len() == 1 && !pass {
                    return Some(Some(play(v, self.plays[0])));
                }
                self.head = Some(Head::Play);
                self.wanted.extend(self.plays.iter().filter_map(play_index));
                self.wanted.sort_unstable();
                self.wanted.dedup();
                featurize(v, v.public.current, &mut self.input);
                // The legal moves are a net input too; in a Bomb Window without the Pass.
                for i in &self.wanted {
                    self.input.push(FEATURES + *i as usize, 1.0);
                }
                if pass {
                    if !v.public.is_bomb_window_seat(v.seat) {
                        self.input.push(FEATURES + PASS_INDEX as usize, 1.0);
                    }
                    self.wanted.push(PASS_INDEX); // the highest index a play has
                }
                return None;
            }
            Pending::Wish(_) => {
                self.head = Some(Head::Wish);
                14
            }
            Pending::Dragon { .. } => {
                self.head = Some(Head::Dragon);
                2
            }
            Pending::Schupfen(_) => panic!("Schupfen has its own net"),
        };
        self.wanted.extend(0..options);
        featurize(v, v.seat, &mut self.input);
        None
    }

    pub fn query(&self) -> Query<'_> {
        Query { input: &self.input, head: self.head.expect("asked"), wanted: &self.wanted }
    }

    /// The head this Decision reads, once asked.
    pub fn head(&self) -> Head {
        self.head.expect("asked")
    }

    /// The options' indices in the head's output: sorted Intent indices for a
    /// play (the Pass last), 0..n for the Wish and the Dragon.
    pub fn wanted(&self) -> &[u16] {
        &self.wanted
    }

    /// The logits of this Decision out of a head's full output row.
    pub fn gather(&self, row: &[f32]) -> Vec<f32> {
        self.wanted.iter().map(|i| row[*i as usize]).collect()
    }

    /// How many options share the logits.
    pub fn options(&self) -> usize {
        self.wanted.len()
    }

    /// The share of a play or pass in the softmax of `logits`: negative when it is
    /// illegal, 1 for the one play without a logit.
    pub fn probability(&self, action: &Action, logits: &[f32]) -> f64 {
        let index = match action {
            Action::Pass => PASS_INDEX,
            Action::Play(c) if self.plays.contains(c) => match play_index(c) {
                Some(i) => i,
                None => return 1.0,
            },
            _ => return -1.0,
        };
        let Ok(at) = self.wanted.binary_search(&index) else { return -1.0 };
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|l| ((l - top) as f64).exp()).sum();
        ((logits[at] - top) as f64).exp() / sum
    }

    pub fn best(&self, v: &View, logits: &[f32]) -> Action {
        let top = (0..logits.len())
            .reduce(|a, b| if logits[b] > logits[a] { b } else { a })
            .expect("a logit per option");
        match v.public.pending {
            Pending::Wish(_) => Action::Wish(if top == 0 { 0 } else { top as u8 + 1 }),
            Pending::Dragon { winner, .. } => Action::Dragon((winner + [3, 1][top]) % 4),
            _ if self.wanted[top] == PASS_INDEX => Action::Pass,
            _ => {
                let same = || self.plays.iter().filter(|c| play_index(c) == Some(self.wanted[top]));
                let first = same().next().expect("a play per logit");
                // Several ways to play one Intent share a logit: keep the hand whole.
                let best = if same().nth(1).is_none() {
                    first
                } else {
                    same().min_by_key(|c| (resolution_cost(v.hand, c.cards), **c)).unwrap()
                };
                play(v, *best)
            }
        }
    }

    /// Every legal play, best first; those without a logit last. For the Wish and the
    /// Dragon, every option best first.
    fn ranked(&self, v: &View, logits: &[f32]) -> Vec<Action> {
        if let Pending::Wish(_) | Pending::Dragon { .. } = v.public.pending {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
            return order
                .into_iter()
                .map(|i| match v.public.pending {
                    Pending::Wish(_) => Action::Wish(if i == 0 { 0 } else { i as u8 + 1 }),
                    Pending::Dragon { winner, .. } => Action::Dragon((winner + [3, 1][i]) % 4),
                    _ => unreachable!(),
                })
                .collect();
        }
        if self.head != Some(Head::Play) {
            return Vec::new();
        }
        let rows = self.plays.iter().map(|c| {
            let logit = play_index(c).map(|i| logits[self.wanted.binary_search(&i).unwrap()]);
            (logit, resolution_cost(v.hand, c.cards), Some(*c))
        });
        let mut rows: Vec<_> = rows.collect();
        if self.wanted.last() == Some(&PASS_INDEX) {
            rows.push((logits.last().copied(), (0, 0), None));
        }
        rows.sort_by(|a, b| {
            let by_logit = match (a.0, b.0) {
                (Some(x), Some(y)) => y.total_cmp(&x),
                (None, None) => Ordering::Equal,
                (x, _) => if x.is_some() { Ordering::Less } else { Ordering::Greater },
            };
            by_logit.then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });
        rows.iter().map(|r| r.2.map_or(Action::Pass, |c| play(v, c))).collect()
    }
}

fn play(v: &View, c: Combo) -> Action {
    if v.public.is_bomb_window_seat(v.seat) {
        Action::Bomb(v.seat, c)
    } else {
        Action::Play(c)
    }
}
