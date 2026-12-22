//! Round state and transitions: a port of `tichu_engine`, changed in place.

use crate::cards::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Pass,
    Play(Combo),
    /// An out-of-turn bomb by this seat.
    Bomb(u8, Combo),
    /// 0 = no wish.
    Wish(u8),
    /// The seat that gets the trick.
    Dragon(u8),
    /// To the next seat, the partner and the previous seat.
    Schupfen([u8; 3]),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pending {
    None,
    Schupfen([[u8; 3]; 4]),
    Dragon { winner: u8, points: i32 },
    Wish(u8),
}

/// The open trick. Only its top, its owner, who passed since, and its points matter.
#[derive(Clone, Copy, Default, Debug)]
pub struct Trick {
    pub top: Option<Combo>,
    pub leader: Option<u8>,
    pub passes: u8,
    pub points: i32,
}

/// Round-long facts per seat (the "Rich History Block", ADR-0044).
#[derive(Clone, Copy, Debug)]
pub struct History {
    /// [type * 3 + who was winning] = highest rank declined.
    pub declined_ctx: [[i32; 18]; 4],
    pub declined_counts: [[i32; 6]; 4],
    /// Longest pair step and straight declined.
    pub declined_lengths: [[i32; 2]; 4],
    pub declined_stake: [i32; 4],
    pub declined_bomb: [i32; 4],
    /// Bit per rank - 2: proven void / passed up a chance to fulfil the wish.
    pub wish_void: [u16; 4],
    pub wish_soft: [u16; 4],
    pub lead_high_single: [i32; 4],
    pub card_play_order: [i32; 56],
    pub plays_so_far: i32,
    /// (tricks led, lowest single led)
    pub lead_summary: [[i32; 2]; 4],
    /// (passes, decisions)
    pub pass_stats: [[i32; 2]; 4],
}

impl Default for History {
    fn default() -> Self {
        History {
            declined_ctx: [[0; 18]; 4],
            declined_counts: [[0; 6]; 4],
            declined_lengths: [[0; 2]; 4],
            declined_stake: [0; 4],
            declined_bomb: [0; 4],
            wish_void: [0; 4],
            wish_soft: [0; 4],
            lead_high_single: [0; 4],
            card_play_order: [0; 56],
            plays_so_far: 0,
            lead_summary: [[0; 2]; 4],
            pass_stats: [[0; 2]; 4],
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct OutOrder {
    n: usize,
    seats: [u8; 4],
}

impl OutOrder {
    pub fn get(&self) -> &[u8] {
        &self.seats[..self.n]
    }
    pub fn push(&mut self, seat: u8) {
        if self.n < 4 && !self.get().contains(&seat) {
            self.seats[self.n] = seat;
            self.n += 1;
        }
    }
}

/// What every seat can see.
#[derive(Clone, Debug)]
pub struct Public {
    pub current: u8,
    pub hand_sizes: [u8; 4],
    /// Game score, this round's banked points included.
    pub scores: [i32; 2],
    pub trick: Trick,
    /// 0 = none.
    pub wish: u8,
    pub pending: Pending,
    pub round_points: [i32; 4],
    pub out_order: OutOrder,
    /// Bit per seat.
    pub tichu: u8,
    pub grand: u8,
    pub played_by: [Cards; 4],
    pub history: History,
}

impl Public {
    pub fn new(current: u8, hand_sizes: [u8; 4], scores: [i32; 2], pending: Pending) -> Self {
        Public {
            current,
            hand_sizes,
            scores,
            trick: Trick::default(),
            wish: 0,
            pending,
            round_points: [0; 4],
            out_order: OutOrder::default(),
            tichu: 0,
            grand: 0,
            played_by: [0; 4],
            history: History::default(),
        }
    }

    pub fn played(&self) -> Cards {
        self.played_by.iter().fold(0, |a, b| a | b)
    }

    pub fn scores_at_round_start(&self) -> [i32; 2] {
        let p = &self.round_points;
        [self.scores[0] - p[0] - p[2], self.scores[1] - p[1] - p[3]]
    }

    /// The owner of a trick topped by a single Dragon, with every other seat out of
    /// it, may bomb its own Dragon (ADR-0048).
    fn is_dragon_owner_at_closing_pass(&self, seat: u8) -> bool {
        self.pending == Pending::None
            && seat == self.current
            && self.trick.leader == Some(seat)
            && self.trick.top.is_some_and(|t| t.is_single(DRAGON))
    }

    /// Whether a Play Decision of `seat` is an out-of-turn bomb offer.
    pub fn is_bomb_window_seat(&self, seat: u8) -> bool {
        seat != self.current || self.is_dragon_owner_at_closing_pass(seat)
    }

    /// Bit per seat already offered a Tichu call: it has played a card.
    pub fn asked_tichu(&self) -> u8 {
        (0..4).fold(0, |m, s| m | ((self.played_by[s] != 0) as u8) << s) & !self.grand
    }

    fn bank(&mut self, seat: u8, points: i32) {
        self.scores[seat as usize % 2] += points;
        self.round_points[seat as usize] += points;
    }

    /// `start` if it still holds cards, else the next seat that does.
    fn next_active_from(&self, start: u8) -> u8 {
        (0..4).map(|o| (start + o) % 4).find(|s| self.hand_sizes[*s as usize] > 0).unwrap_or(start)
    }

    /// The seat after `seat`, or None when the turn would come back to the trick's
    /// owner, which ends the trick.
    fn next_in_trick(&self, seat: u8) -> Option<u8> {
        let Some(leader) = self.trick.leader else { return Some((seat + 1) % 4) };
        for o in 1..=4 {
            let s = (seat + o) % 4;
            if s == leader {
                return None;
            }
            if self.trick.passes >> s & 1 == 0 && self.hand_sizes[s as usize] > 0 {
                return Some(s);
            }
        }
        None
    }

    fn three_out(&self) -> bool {
        self.hand_sizes.iter().filter(|s| **s == 0).count() >= 3
    }

    /// Whether the first two seats out are partners.
    fn is_slam(&self) -> bool {
        matches!(self.out_order.get(), [a, b, ..] if a % 2 == b % 2)
    }

    /// Note one Play or Pass of `seat` in the history, before it is applied.
    fn record(&mut self, seat: u8, play: Option<&Combo>) {
        let h = &mut self.history;
        let s = seat as usize;
        h.pass_stats[s][1] += 1;
        if let Some(c) = play {
            h.plays_so_far += 1;
            for card in iter(c.cards) {
                h.card_play_order[card as usize] = h.plays_so_far;
            }
            if self.trick.leader.is_none() {
                h.lead_summary[s][0] += 1;
                if c.kind == Kind::Single && c.cards < 1 << 52 {
                    let rank = c.rank as i32 / 2;
                    let low = &mut h.lead_summary[s][1];
                    *low = if *low == 0 { rank } else { rank.min(*low) };
                    h.lead_high_single[s] = h.lead_high_single[s].max(rank);
                }
                // Leading, a held card of the wished rank would have to be played.
                if self.wish != 0 && !c.fulfils(self.wish) {
                    h.wish_void[s] |= 1 << (self.wish - 2);
                }
            }
        } else {
            h.pass_stats[s][0] += 1;
            match &self.trick.top {
                None => {}
                Some(top) if top.is_bomb() || top.is_single(DOG) => h.declined_bomb[s] += 1,
                Some(top) => {
                    let t = top.kind as usize;
                    let rank = match top.kind {
                        Kind::Single => (top.rank as i32 / 2).clamp(1, 14),
                        _ => top.rank as i32,
                    };
                    let winning = match self.trick.leader {
                        None => 2,
                        Some(l) => (l % 2 != seat % 2) as usize,
                    };
                    let ctx = &mut h.declined_ctx[s][t * 3 + winning];
                    *ctx = rank.max(*ctx);
                    h.declined_counts[s][t] += 1;
                    if t >= Kind::PairStep as usize {
                        let len = &mut h.declined_lengths[s][t - Kind::PairStep as usize];
                        *len = (top.len as i32).max(*len);
                    }
                    h.declined_stake[s] = h.declined_stake[s].max(self.trick.points);
                }
            }
        }
        if self.wish != 0 && !play.is_some_and(|c| c.fulfils(self.wish)) {
            h.wish_soft[s] |= 1 << (self.wish - 2);
        }
    }
}

/// All four hands plus the public state.
#[derive(Clone, Debug)]
pub struct Game {
    pub hands: [Cards; 4],
    pub public: Public,
    /// Cards each seat got in the exchange, from its next seat, partner and previous
    /// seat (NO_CARD = unknown).
    pub received: [[u8; 3]; 4],
}

/// One seat's view.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub seat: u8,
    pub hand: Cards,
    pub public: &'a Public,
    pub received: [u8; 3],
    /// To the next seat, the partner and the previous seat.
    pub given: [u8; 3],
}

impl View<'_> {
    /// The plays this seat may make now; returns whether passing is legal too. Out of
    /// turn that is every bomb that beats the top, plus Pass.
    pub fn legal_plays(&self, out: &mut Vec<Combo>) -> bool {
        let p = self.public;
        if !p.is_bomb_window_seat(self.seat) {
            return legal_plays(self.hand, p.trick.top.as_ref(), p.wish, out);
        }
        out.clear();
        if let Some(top) = &p.trick.top {
            bombs(self.hand, out);
            out.retain(|b| b.beats(top));
        }
        true
    }
}

impl Game {
    /// The state at the Schupfen Decision.
    pub fn at_schupfen(hands: [Cards; 4], scores: [i32; 2], grand: u8) -> Self {
        let sizes = hands.map(|h| h.count_ones() as u8);
        let mut public = Public::new(0, sizes, scores, Pending::Schupfen([[NO_CARD; 3]; 4]));
        public.grand = grand;
        Game { hands, public, received: [[NO_CARD; 3]; 4] }
    }

    pub fn view(&self, seat: u8) -> View<'_> {
        let got = |o: u8, slot: usize| self.received[((seat + o) % 4) as usize][slot];
        View {
            seat,
            hand: self.hands[seat as usize],
            public: &self.public,
            received: self.received[seat as usize],
            given: [got(1, 2), got(2, 1), got(3, 0)],
        }
    }

    /// Whether `seat` holds a bomb it may play out of turn now.
    fn may_bomb(&self, seat: u8) -> bool {
        let p = &self.public;
        let hand = self.hands[seat as usize];
        if p.pending != Pending::None || !p.is_bomb_window_seat(seat) || bomb_count(hand) == 0 {
            return false;
        }
        let Some(top) = &p.trick.top else { return false };
        let mut out = Vec::new();
        bombs(hand, &mut out);
        out.iter().any(|b| b.beats(top))
    }

    /// Apply a legal action. Returns whether the round is over (and then scored).
    pub fn step(&mut self, action: Action) -> bool {
        let seat = self.public.current;
        match action {
            Action::Schupfen(cards) => self.schupfen(cards),
            Action::Dragon(target) => {
                let Pending::Dragon { winner, points } = self.public.pending else {
                    panic!("no Dragon to give")
                };
                self.public.bank(target, points);
                self.public.current = self.public.next_active_from(winner);
                self.public.pending = Pending::None;
                self.finish_if_done()
            }
            Action::Wish(rank) => self.wish(rank),
            Action::Pass => {
                self.public.record(seat, None);
                self.public.trick.passes |= 1 << seat;
                self.advance(seat, None)
            }
            Action::Play(c) if c.is_single(DOG) => {
                self.public.record(seat, Some(&c));
                self.spend(seat, c.cards);
                let p = &mut self.public;
                p.trick = Trick::default();
                p.current = p.next_active_from((seat + 2) % 4);
                self.finish_if_done()
            }
            Action::Play(c) => self.play(seat, c),
            Action::Bomb(bomber, c) => self.play(bomber, c),
        }
    }

    fn spend(&mut self, seat: u8, cards: Cards) {
        let s = seat as usize;
        self.hands[s] &= !cards;
        let p = &mut self.public;
        p.hand_sizes[s] = self.hands[s].count_ones() as u8;
        p.played_by[s] |= cards;
        if p.hand_sizes[s] == 0 {
            p.out_order.push(seat);
        }
    }

    fn play(&mut self, seat: u8, c: Combo) -> bool {
        self.public.record(seat, Some(&c));
        self.spend(seat, c.cards);
        let p = &mut self.public;
        let points = p.trick.points + points(c.cards);
        p.trick = Trick { top: Some(c), leader: Some(seat), passes: 0, points };
        if c.cards >> MAHJONG & 1 == 1 {
            // The wish comes first; its step moves the turn on and ends the round.
            p.pending = Pending::Wish(seat);
            return false;
        }
        self.advance(seat, Some(&c))
    }

    fn wish(&mut self, rank: u8) -> bool {
        let p = &mut self.public;
        let Pending::Wish(wisher) = p.pending else { panic!("no wish to make") };
        p.current = p
            .next_in_trick(wisher)
            .unwrap_or_else(|| p.next_active_from(p.trick.leader.unwrap_or(wisher)));
        p.wish = rank;
        p.pending = Pending::None;
        if p.three_out() || p.is_slam() {
            if let Some(leader) = p.trick.leader {
                p.bank(leader, p.trick.points);
                p.trick = Trick::default();
            }
        }
        self.finish_if_done()
    }

    /// Move the turn on after `seat` played or passed, banking a finished trick.
    fn advance(&mut self, seat: u8, played: Option<&Combo>) -> bool {
        let p = &mut self.public;
        let next = p.next_in_trick(seat);
        if let (Some(winner), true) = (p.trick.leader, next.is_none() || p.three_out()) {
            let Trick { top, points, .. } = std::mem::take(&mut p.trick);
            if top.is_some_and(|t| t.is_single(DRAGON)) {
                p.pending = Pending::Dragon { winner, points };
                p.current = winner;
            } else {
                p.bank(winner, points);
                p.current = next.unwrap_or_else(|| p.next_active_from(winner));
            }
        } else {
            p.current = next.unwrap_or((seat + 1) % 4);
        }
        if p.wish != 0 && played.is_some_and(|c| c.fulfils(p.wish)) {
            p.wish = 0;
        }
        p.pending == Pending::None && self.finish_if_done()
    }

    fn schupfen(&mut self, cards: [u8; 3]) -> bool {
        let p = &mut self.public;
        let Pending::Schupfen(submitted) = &mut p.pending else { panic!("not at Schupfen") };
        submitted[p.current as usize] = cards;
        let all = *submitted;
        if all.iter().any(|s| s[0] == NO_CARD) {
            p.current = (p.current + 1) % 4;
            return false;
        }
        for (s, sent) in all.iter().enumerate() {
            for (o, c) in sent.iter().enumerate() {
                self.hands[s] &= !(1 << c);
                self.hands[(s + o + 1) % 4] |= 1 << c;
            }
        }
        for s in 0..4 {
            self.received[s] = [all[(s + 1) % 4][2], all[(s + 2) % 4][1], all[(s + 3) % 4][0]];
            p.hand_sizes[s] = self.hands[s].count_ones() as u8;
        }
        p.current = self.hands.iter().position(|h| h >> MAHJONG & 1 == 1).unwrap_or(0) as u8;
        p.pending = Pending::None;
        false
    }

    /// Score the round if it is over, and clear what only lives for a round.
    fn finish_if_done(&mut self) -> bool {
        let p = &mut self.public;
        let slam = p.is_slam();
        if !slam && !p.three_out() {
            return false;
        }
        let first = p.out_order.get().first().copied().unwrap_or(0);
        let mut scores = p.scores;
        if slam {
            scores = p.scores_at_round_start();
            scores[first as usize % 2] += 200;
        } else if let Some(last) = self.hands.iter().position(|h| *h != 0) {
            let taken = p.round_points[last];
            scores[last % 2] -= taken;
            scores[first as usize % 2] += taken;
            scores[1 - last % 2] += points(self.hands[last]);
        }
        for s in 0..4u8 {
            let sign = if s == first { 1 } else { -1 };
            let called = 100 * (p.tichu >> s & 1) as i32 + 200 * (p.grand >> s & 1) as i32;
            scores[s as usize % 2] += sign * called;
        }
        // The turn, trick, wish and pending decision stay, as in the Python engine.
        *p = Public {
            trick: p.trick,
            wish: p.wish,
            ..Public::new(p.current, p.hand_sizes, scores, p.pending)
        };
        self.received = [[NO_CARD; 3]; 4];
        true
    }

    /// When the current seat's Pass would end the trick and somebody may still bomb:
    /// the state after that Pass with the trick open, and the seats to ask in order.
    pub fn final_pass_window(&self) -> Option<(Game, VecDeque<u8>)> {
        let p = &self.public;
        let passer = p.current;
        let leader = p.trick.leader?;
        if p.pending != Pending::None || p.trick.top.is_none() || p.next_in_trick(passer).is_some() {
            return None;
        }
        if self.hands.iter().all(|h| bomb_count(*h) == 0) {
            return None;
        }
        let mut closing = self.clone();
        closing.public.record(passer, None);
        closing.public.trick.passes |= 1 << passer;
        closing.public.current = leader;
        let seats: VecDeque<u8> =
            (1..=4).map(|o| (passer + o) % 4).filter(|s| closing.may_bomb(*s)).collect();
        (!seats.is_empty()).then_some((closing, seats))
    }

    /// Seats to offer a bomb after `actor` took `action`, in order.
    fn bomb_window_queue(&self, action: &Action, actor: u8) -> VecDeque<u8> {
        let p = &self.public;
        if *action == Action::Pass || p.pending != Pending::None || p.trick.top.is_none() {
            return VecDeque::new();
        }
        (1..4).map(|o| (actor + o) % 4).filter(|s| *s != p.current && self.may_bomb(*s)).collect()
    }
}

/// A round in progress: the state plus the pending Bomb Window (ADR-0045, ADR-0047).
#[derive(Clone)]
pub struct Round {
    pub game: Game,
    queue: VecDeque<u8>,
    /// The state to pass on if everybody declines the closing window.
    resume: Option<Box<Game>>,
}

impl Round {
    pub fn new(game: Game) -> Self {
        Round { game, queue: VecDeque::new(), resume: None }
    }

    /// The seat to ask next, and whether it is asked in a Bomb Window.
    pub fn next_actor(&self) -> (u8, bool) {
        match self.queue.front() {
            Some(s) => (*s, true),
            None => (self.game.public.current, false),
        }
    }

    /// The open Bomb Window as a number: the seats still to ask, and whether it is the
    /// closing one.
    pub fn window_key(&self) -> u64 {
        self.queue.iter().fold(1, |k, s| k << 2 | *s as u64) << 1 | self.resume.is_some() as u64
    }

    /// Apply the answer of `next_actor`'s seat; returns whether the round is over.
    pub fn apply(&mut self, action: Action) -> bool {
        let (actor, in_window) = self.next_actor();
        self.queue.pop_front();
        if in_window && action == Action::Pass {
            if !self.queue.is_empty() {
                return false;
            }
            let Some(resume) = self.resume.take() else { return false };
            self.game = *resume;
            let passer = self.game.public.current;
            return self.step(Action::Pass, passer);
        }
        if !in_window && action == Action::Pass {
            if let Some((closing, seats)) = self.game.final_pass_window() {
                self.resume = Some(Box::new(std::mem::replace(&mut self.game, closing)));
                self.queue = seats;
                return false;
            }
        }
        self.resume = None; // a bomb on the closing state replaces the Pass
        self.step(action, actor)
    }

    /// A bomb by any seat, at any moment the trick is open: how a recorded human
    /// Round can bomb outside a Bomb Window. Self-play never asks for this.
    pub fn interrupt(&mut self, action: Action) -> bool {
        self.resume = None;
        let actor = match action {
            Action::Bomb(seat, _) => seat,
            _ => panic!("interrupt takes a bomb"),
        };
        self.step(action, actor)
    }

    fn step(&mut self, action: Action, actor: u8) -> bool {
        let done = self.game.step(action);
        self.queue =
            if done { VecDeque::new() } else { self.game.bomb_window_queue(&action, actor) };
        done
    }
}
