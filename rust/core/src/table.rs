//! Many Rounds at once, answered by nets that live elsewhere (ADR-0050 phase 3).
//!
//! The table plays every Round the way `tichu_eval.play_full.play_full_round` does
//! with greedy `MLAgent`s: Grand Tichu Calls on the first 8 cards in seat order,
//! Schupfen, then Plays with Bomb Windows, a Tichu Call at each seat's first non-Pass
//! Play. Each `asks` hands out the Decisions that need a net, grouped by net and
//! agent; `answer` takes their logits and plays on until every Round needs a net
//! again. A Decision with one legal option is played without asking.
use crate::bot::{is_call, schupfen_from_logits, Question};
use crate::cards::Cards;
use crate::engine::{Action, Game, Pending, Public, Round};
use crate::features::featurize;
use crate::net::{Head, SparseInput};

/// Which net a Decision needs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Net {
    Grand = 0,
    Schupfen = 1,
    Tichu = 2,
    Policy = 3,
}

pub struct Ask {
    pub round: usize,
    pub net: Net,
    pub agent: u8,
    /// The seat deciding, and whether it is asked in a Bomb Window.
    pub seat: u8,
    pub window: bool,
    /// The Feature Vector and, for a Play, the legal moves after it.
    pub input: SparseInput,
}

enum Stage {
    /// The Grand Tichu Call of this seat is next.
    Grand(u8),
    Play,
    Done,
}

pub struct TableRound {
    agents: [u8; 4],
    hands: [Cards; 4],
    prefixes: [Cards; 4],
    start: [i32; 2],
    grand: u8,
    /// The Tichu callers (the game state forgets them when the Round is scored).
    tichu: u8,
    stage: Stage,
    round: Option<Round>,
    asked: u8,
    first_out: Option<u8>,
    /// A Play waiting for its seat's Tichu Call.
    chosen: Option<Action>,
    question: Question,
    /// Every Decision in order: (seat, action), with the Calls as
    /// `Call(seat, grand, called)`. For checks against Python.
    pub log: Vec<Logged>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Logged {
    Move(u8, Action),
    Call { seat: u8, grand: bool, called: bool },
}

/// What a finished Round scored, per team.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    /// Game score now minus at the start.
    pub total: [i32; 2],
    /// The Tichu and Grand Tichu Calls' part of it.
    pub bonus: [i32; 2],
}

impl TableRound {
    pub fn new(hands: [Cards; 4], prefixes: [Cards; 4], start: [i32; 2], agents: [u8; 4]) -> Self {
        TableRound {
            agents,
            hands,
            prefixes,
            start,
            grand: 0,
            tichu: 0,
            stage: Stage::Grand(0),
            round: None,
            asked: 0,
            first_out: None,
            chosen: None,
            question: Question::default(),
            log: Vec::new(),
        }
    }

    pub fn done(&self) -> bool {
        matches!(self.stage, Stage::Done)
    }

    pub fn outcome(&self) -> Option<Outcome> {
        if !self.done() {
            return None;
        }
        let s = self.round.as_ref().unwrap().game.public.scores;
        let mut bonus = [0, 0];
        for seat in 0..4u8 {
            let won = Some(seat) == self.first_out;
            let sign = if won { 1 } else { -1 };
            if self.tichu >> seat & 1 == 1 {
                bonus[seat as usize % 2] += 100 * sign;
            }
            if self.grand >> seat & 1 == 1 {
                bonus[seat as usize % 2] += 200 * sign;
            }
        }
        Some(Outcome { total: [s[0] - self.start[0], s[1] - self.start[1]], bonus })
    }

    /// Play on until a net is needed. None when the Round is over.
    pub fn advance(&mut self, index: usize) -> Option<Ask> {
        loop {
            match self.stage {
                Stage::Done => return None,
                Stage::Grand(4) => {
                    self.round = Some(Round::new(Game::at_schupfen(self.hands, self.start, self.grand)));
                    self.asked = self.grand;
                    self.stage = Stage::Play;
                }
                Stage::Grand(seat) => {
                    if self.grand >> ((seat + 2) % 4) & 1 == 1 {
                        // Never on top of the partner's Grand Tichu (no forward).
                        self.stage = Stage::Grand(seat + 1);
                        continue;
                    }
                    let mut public = Public::new(seat, [8; 4], self.start, Pending::None);
                    public.grand = self.grand;
                    let game = Game { hands: self.prefixes, public, received: [[crate::cards::NO_CARD; 3]; 4] };
                    let mut input = SparseInput::default();
                    featurize(&game.view(seat), seat, &mut input);
                    return Some(Ask { round: index, net: Net::Grand, agent: self.agents[seat as usize], seat, window: false, input });
                }
                Stage::Play => {
                    let round = self.round.as_mut().unwrap();
                    if let Some(action) = self.chosen.take() {
                        self.apply(action);
                        continue;
                    }
                    let (actor, window) = round.next_actor();
                    let v = round.game.view(actor);
                    let agent = self.agents[actor as usize];
                    if let Pending::Schupfen(_) = v.public.pending {
                        let mut input = SparseInput::default();
                        featurize(&v, v.seat, &mut input);
                        return Some(Ask { round: index, net: Net::Schupfen, agent, seat: actor, window, input });
                    }
                    match self.question.ask(&v) {
                        Some(Some(action)) => {
                            if let Some(ask) = self.choose(index, action) {
                                return Some(ask);
                            }
                        }
                        Some(None) => panic!("seat {actor} has no legal move"),
                        None => {
                            let input = std::mem::take(&mut self.question.input);
                            return Some(Ask { round: index, net: Net::Policy, agent, seat: actor, window, input });
                        }
                    }
                }
            }
        }
    }

    /// The actor's move is chosen: ask its Tichu Call first if this is its first
    /// non-Pass Play, else play it.
    fn choose(&mut self, index: usize, action: Action) -> Option<Ask> {
        let round = self.round.as_ref().unwrap();
        let (actor, window) = round.next_actor();
        if round.game.public.pending == Pending::None && action != Action::Pass && self.asked >> actor & 1 == 0 {
            self.asked |= 1 << actor;
            self.chosen = Some(action);
            let v = round.game.view(actor);
            let mut input = SparseInput::default();
            featurize(&v, v.public.current, &mut input);
            return Some(Ask { round: index, net: Net::Tichu, agent: self.agents[actor as usize], seat: actor, window, input });
        }
        self.apply(action);
        None
    }

    fn apply(&mut self, action: Action) {
        let round = self.round.as_mut().unwrap();
        self.log.push(Logged::Move(round.next_actor().0, action));
        let done = round.apply(action);
        if self.first_out.is_none() {
            self.first_out = round.game.public.out_order.get().first().copied();
        }
        if done {
            self.stage = Stage::Done;
        }
    }

    /// The answer to the last `Ask`: the logits of its net. For the policy, the
    /// full output row of the head this Decision reads.
    pub fn answer(&mut self, index: usize, net: Net, logits: &[f32]) -> Option<Ask> {
        match (net, &self.stage) {
            (Net::Grand, Stage::Grand(seat)) => {
                let seat = *seat;
                self.grand |= (is_call(logits) as u8) << seat;
                self.log.push(Logged::Call { seat, grand: true, called: is_call(logits) });
                self.stage = Stage::Grand(seat + 1);
            }
            (Net::Tichu, Stage::Play) => {
                let round = self.round.as_mut().unwrap();
                let (actor, _) = round.next_actor();
                let call = (is_call(logits) as u8) << actor;
                self.log.push(Logged::Call { seat: actor, grand: false, called: call != 0 });
                round.game.public.tichu |= call;
                self.tichu |= call;
            }
            (Net::Schupfen, Stage::Play) => {
                let round = self.round.as_ref().unwrap();
                let (actor, _) = round.next_actor();
                let hand = round.game.hands[actor as usize];
                self.apply(schupfen_from_logits(hand, logits));
            }
            (Net::Policy, Stage::Play) => {
                let round = self.round.as_ref().unwrap();
                let (actor, _) = round.next_actor();
                let v = round.game.view(actor);
                let action = self.question.best(&v, &self.question.gather(logits));
                if let Some(ask) = self.choose(index, action) {
                    return Some(ask);
                }
            }
            _ => panic!("an answer from the {net:?} net that this Round did not ask for"),
        }
        self.advance(index)
    }

    /// The answer to the last `Ask` as a choice made outside (a sampled index):
    /// for the policy the action-space index of its head (play: Intent index,
    /// wish: 0 = none or 1..13 for ranks 2..14, Dragon: 0 = left, 1 = right
    /// opponent of the winner), for Schupfen the three card slots (next,
    /// partner, previous), for a Call 1 or 0. Err when the choice is not legal.
    pub fn answer_choice(&mut self, index: usize, net: Net, choice: &[i64]) -> Result<Option<Ask>, String> {
        let pick = |n: usize, at: Option<usize>| -> Result<Vec<f32>, String> {
            let at = at.ok_or("not a legal choice")?;
            let mut l = vec![f32::NEG_INFINITY; n];
            l[at] = 0.0;
            Ok(l)
        };
        match net {
            Net::Grand | Net::Tichu => {
                let c = *choice.first().ok_or("one value")?;
                if c != 0 && c != 1 {
                    return Err("a Call is 0 or 1".into());
                }
                Ok(self.answer(index, net, &[0.0, if c == 1 { 1.0 } else { -1.0 }]))
            }
            Net::Schupfen => {
                let round = self.round.as_ref().ok_or("no Round yet")?;
                let (actor, _) = round.next_actor();
                let hand = round.game.hands[actor as usize];
                if choice.len() != 3 {
                    return Err("three card slots".into());
                }
                let cards: Vec<u8> = choice.iter().map(|c| *c as u8).collect();
                if choice.iter().any(|c| !(0..56).contains(c) || hand >> c & 1 == 0)
                    || cards[0] == cards[1] || cards[1] == cards[2] || cards[0] == cards[2]
                {
                    return Err("three different cards of the hand".into());
                }
                let mut l = vec![-1.0f32; 168];
                for (slot, c) in cards.iter().enumerate() {
                    l[slot * 56 + *c as usize] = 1.0;
                }
                Ok(self.answer(index, net, &l))
            }
            Net::Policy => {
                let c = *choice.first().ok_or("one value")?;
                let wanted = self.question.wanted();
                let at = match self.question.head() {
                    Head::Play => wanted.binary_search(&(c as u16)).ok().filter(|_| c >= 0),
                    _ => (c >= 0 && (c as usize) < wanted.len()).then_some(c as usize),
                };
                let l = pick(wanted.len(), at)?;
                // `answer` gathers from a full row; pass one built to gather to `l`.
                let mut row = vec![f32::NEG_INFINITY; *wanted.iter().max().unwrap_or(&0) as usize + 1];
                for (k, w) in wanted.iter().enumerate() {
                    row[*w as usize] = l[k];
                }
                Ok(self.answer(index, net, &row))
            }
        }
    }

    /// The Behavioral Drift Benchmark's rows of this finished Round (`drift::record`).
    pub fn drift(&self) -> (Vec<crate::drift::Row>, crate::drift::Outcome) {
        use crate::drift::{record, Move};
        let mut grand = [false; 4];
        let mut moves = Vec::new();
        let mut tichu = None;
        for l in &self.log {
            match *l {
                Logged::Call { seat, grand: true, called } => grand[seat as usize] = called,
                Logged::Call { grand: false, called, .. } => tichu = Some(called),
                Logged::Move(_, action) => moves.push(Move { action, tichu: tichu.take() }),
            }
        }
        record(self.hands, self.prefixes, self.start, grand, &moves)
    }

    /// Every seat's cards now; during the Grand Tichu Calls, the first 8 cards.
    pub fn hands_now(&self) -> [Cards; 4] {
        self.round.as_ref().map_or(self.prefixes, |r| r.game.hands)
    }

    /// The options of the pending policy Decision (see `Question::wanted`).
    pub fn policy_options(&self) -> &[u16] {
        self.question.wanted()
    }

    /// The head the policy answer must come from.
    pub fn policy_head(&self) -> Head {
        self.question.head()
    }
}
