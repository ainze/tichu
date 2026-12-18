//! Behavioral Drift Benchmark: the per-Decision facts (ADR-0050 phase 6).
//!
//! A port of `tichu_eval.drift_recorder`: one row per Decision with the situation
//! it was taken in and the chosen Action, one row per Round with its outcome.
//! Metrics are computed from these rows in Python (`drift_metrics`); nothing is
//! counted here. Two sources: Rounds the benchmark played (`record`, from the
//! Decisions in order) and human BSW Rounds (`record_bsw`, from the replay).
use crate::bsw::{Kind as BswKind, Recorded, Replay};
use crate::cards::*;
use crate::engine::{Action, Game, Pending, Public, Round};

/// A fact's value, as the Python row holds it.
#[derive(Clone, Debug, PartialEq)]
pub enum F {
    B(bool),
    I(i64),
    X(f64),
    S(&'static str),
    Null,
}

pub type Facts = Vec<(&'static str, F)>;

/// One Decision: the seat, its kind (grand, schupfen, tichu, play, bomb_window,
/// wish, dragon) and its facts.
#[derive(Clone, Debug)]
pub struct Row {
    pub seat: u8,
    pub kind: &'static str,
    pub facts: Facts,
}

/// One Round's outcome. `tricks` is None for human Rounds.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub totals: [i32; 2],
    pub call_bonus: [i32; 2],
    pub grand: Vec<u8>,
    pub tichu: Vec<u8>,
    pub out_order: Vec<u8>,
    pub tricks: Option<([u32; 4], u32)>,
    /// None: no rank was wished; else whether a natural card of it was played later.
    pub wish_fulfilled: Option<bool>,
    pub mahjong_played: bool,
    pub dragon_played: bool,
}

/// What a Decision chose: an Action, or the answer to a Call.
#[derive(Clone, Copy, Debug)]
pub enum Choice {
    Act(Action),
    Called(bool),
}

/// Round-long facts gathered Decision by Decision (`RoundTracker`).
#[derive(Default)]
struct Tracker {
    played: Cards,
    wish: u8,
    fulfilled: Option<bool>,
}

impl Tracker {
    fn observe(&mut self, kind: &str, action: &Action) {
        if kind == "play" {
            if let Action::Play(c) | Action::Bomb(_, c) = action {
                self.played |= c.cards;
                if self.fulfilled == Some(false) && of_rank(c.cards, self.wish) != 0 {
                    self.fulfilled = Some(true);
                }
            }
        }
        if let ("wish", Action::Wish(r)) = (kind, action) {
            if *r != 0 {
                self.wish = *r;
                self.fulfilled = Some(false);
            }
        }
    }
}

fn rank_label(rank: u8) -> &'static str {
    const L: [&str; 13] = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
    L[(rank - 2) as usize]
}

/// A card as a player says it: 2..10, J, Q, K, A or the special's name.
fn card_label(card: u8) -> &'static str {
    match card {
        MAHJONG => "mahjong",
        DOG => "dog",
        PHOENIX => "phoenix",
        DRAGON => "dragon",
        c => rank_label(rank_of(c)),
    }
}

fn callers(p: &Public) -> u8 {
    p.tichu | p.grand
}

fn has(cards: Cards, card: u8) -> bool {
    cards >> card & 1 == 1
}

fn hand_bombs(hand: Cards) -> Vec<Combo> {
    let mut out = Vec::new();
    bombs(hand, &mut out);
    out
}

fn action_label(a: &Action) -> &'static str {
    match a {
        Action::Pass => "pass",
        Action::Play(c) | Action::Bomb(_, c) => match c.kind {
            _ if c.is_bomb() => "bomb",
            crate::cards::Kind::Single => if c.is_single(DOG) { "dog" } else { "single" },
            crate::cards::Kind::Pair => "pair",
            crate::cards::Kind::Triple => "triple",
            crate::cards::Kind::FullHouse => "full_house",
            crate::cards::Kind::Straight => "straight",
            crate::cards::Kind::PairStep => "pair_step",
            _ => "bomb",
        },
        _ => panic!("not a Play: {a:?}"),
    }
}

fn holder(p: &Public, seat: u8) -> &'static str {
    match p.trick.leader {
        None => "none",
        Some(l) if l == seat => "self",
        Some(l) if l % 2 == seat % 2 => "partner",
        Some(_) => "opponent",
    }
}

fn play_facts(g: &Game, seat: u8, action: &Action) -> Facts {
    let p = &g.public;
    let v = g.view(seat);
    let mut legal = Vec::new();
    let pass = v.legal_plays(&mut legal);
    let hand = g.hands[seat as usize];
    let cards = match action {
        Action::Play(c) | Action::Bomb(_, c) => c.cards,
        _ => 0,
    };
    let c = callers(p);
    let top_rank = match p.trick.top {
        None => F::Null,
        Some(t) if t.kind == crate::cards::Kind::Single => F::X(t.rank as f64 / 2.0),
        Some(t) => F::X(t.rank as f64),
    };
    vec![
        ("forced", F::B(legal.len() + pass as usize == 1)),
        ("holder", F::S(holder(p, seat))),
        ("has_beat", F::B(!legal.is_empty())),
        ("bomb_legal", F::B(legal.iter().any(|c| c.is_bomb()))),
        ("partner_called", F::B(c >> ((seat + 2) % 4) & 1 == 1)),
        ("opponent_called", F::B(c >> ((seat + 1) % 4) & 1 == 1 || c >> ((seat + 3) % 4) & 1 == 1)),
        ("trick_points", F::I(p.trick.points as i64)),
        ("top_rank", top_rank),
        ("self_called", F::B(c >> seat & 1 == 1)),
        ("holds_dog", F::B(has(hand, DOG))),
        ("holds_bomb", F::B(bomb_count(hand) > 0)),
        ("plays_dragon", F::B(has(cards, DRAGON))),
        ("plays_phoenix", F::B(has(cards, PHOENIX))),
        ("phoenix_combo_legal", F::B(legal.iter().any(|c| c.cards.count_ones() > 1 && c.has_phoenix()))),
        ("action", F::S(action_label(action))),
    ]
}

fn window_facts(g: &Game, seat: u8, action: &Action) -> Facts {
    let leader = g.public.trick.leader;
    vec![
        ("holder", F::S(if leader.is_some_and(|l| l % 2 == seat % 2) { "partner" } else { "opponent" })),
        ("holds_bomb", F::B(true)),
        ("trick_points", F::I(g.public.trick.points as i64)),
        ("action", F::S(if *action == Action::Pass { "pass" } else { "bomb" })),
    ]
}

fn call_facts(g: &Game, seat: u8, called: bool) -> Facts {
    let hand = g.hands[seat as usize];
    let c = callers(&g.public);
    let power = has(hand, DRAGON) as i64 + has(hand, PHOENIX) as i64 + of_rank(hand, 14).count_ones() as i64;
    vec![
        ("called", F::B(called)),
        ("power", F::I(power)),
        ("n_bombs", F::I(bomb_count(hand) as i64)),
        ("partner_called", F::B(c >> ((seat + 2) % 4) & 1 == 1)),
        ("opponent_called", F::B(c >> ((seat + 1) % 4) & 1 == 1 || c >> ((seat + 3) % 4) & 1 == 1)),
    ]
}

fn schupfen_facts(g: &Game, seat: u8, gifts: [u8; 3]) -> Facts {
    let hand = g.hands[seat as usize];
    let in_bombs = hand_bombs(hand).iter().fold(0, |a, b| a | b.cards);
    vec![
        ("give_next", F::S(card_label(gifts[0]))),
        ("give_partner", F::S(card_label(gifts[1]))),
        ("give_previous", F::S(card_label(gifts[2]))),
        ("holds_dog", F::B(has(hand, DOG))),
        ("holds_dragon", F::B(has(hand, DRAGON))),
        ("holds_phoenix", F::B(has(hand, PHOENIX))),
        ("holds_mahjong", F::B(has(hand, MAHJONG))),
        ("partner_grand", F::B(g.public.grand >> ((seat + 2) % 4) & 1 == 1)),
        ("had_bomb", F::B(in_bombs != 0)),
        ("bomb_broken", F::B(gifts.iter().any(|c| has(in_bombs, *c)))),
    ]
}

fn dragon_facts(g: &Game, seat: u8, target: u8) -> Facts {
    let (nxt, prv) = ((seat + 1) % 4, (seat + 3) % 4);
    // Anything but the next seat reads as the previous one, as in Python (a BSW
    // log can name the giver oddly).
    let (target, other) = if target == nxt { (nxt, prv) } else { (prv, nxt) };
    let sizes = g.public.hand_sizes;
    let (t, o) = (sizes[target as usize], sizes[other as usize]);
    vec![
        ("target", F::S(if target == nxt { "next" } else { "previous" })),
        ("target_cards", F::S(if t > o { "more" } else if t < o { "fewer" } else { "equal" })),
        ("target_called", F::B(callers(&g.public) >> target & 1 == 1)),
    ]
}

/// The row of one Decision taken in `g` (`decision_row`).
pub fn decision(g: &Game, seat: u8, kind: &'static str, choice: Choice) -> Row {
    let facts = match (kind, choice) {
        ("play", Choice::Act(a)) => play_facts(g, seat, &a),
        ("bomb_window", Choice::Act(a)) => window_facts(g, seat, &a),
        ("grand" | "tichu", Choice::Called(c)) => call_facts(g, seat, c),
        ("schupfen", Choice::Act(Action::Schupfen(gifts))) => schupfen_facts(g, seat, gifts),
        ("wish", Choice::Act(Action::Wish(r))) => {
            vec![("wish", F::S(if r == 0 { "none" } else { rank_label(r) }))]
        }
        ("dragon", Choice::Act(Action::Dragon(t))) => dragon_facts(g, seat, t),
        _ => panic!("a {kind} Decision cannot answer {choice:?}"),
    };
    Row { seat, kind, facts }
}

fn kind_of(pending: Pending) -> &'static str {
    match pending {
        Pending::None => "play",
        Pending::Schupfen(_) => "schupfen",
        Pending::Wish(_) => "wish",
        Pending::Dragon { .. } => "dragon",
    }
}

/// The synthetic deal-time state a seat decides its Grand Tichu Call on.
pub fn grand_state(prefixes: [Cards; 4], seat: u8, scores: [i32; 2], grand: u8) -> Game {
    let mut public = Public::new(seat, prefixes.map(|h| h.count_ones() as u8), scores, Pending::None);
    public.grand = grand;
    Game { hands: prefixes, public, received: [[NO_CARD; 3]; 4] }
}

/// One Decision after the Grand Tichu Calls: a move of the seat asked next, with
/// the Tichu Call that seat made just before it (its first non-Pass Play), if any.
#[derive(Clone, Copy, Debug)]
pub struct Move {
    pub action: Action,
    pub tichu: Option<bool>,
}

/// Record a Round the benchmark played: the Grand Tichu Calls in seat order
/// (each seat seeing the callers before it), then every move in order.
pub fn record(hands: [Cards; 4], prefixes: [Cards; 4], start: [i32; 2], grand: [bool; 4],
              moves: &[Move]) -> (Vec<Row>, Outcome) {
    let mut rows = Vec::new();
    let mut gbits = 0u8;
    for seat in 0..4u8 {
        let g = grand_state(prefixes, seat, start, gbits);
        rows.push(decision(&g, seat, "grand", Choice::Called(grand[seat as usize])));
        gbits |= (grand[seat as usize] as u8) << seat;
    }
    let mut round = Round::new(Game::at_schupfen(hands, start, gbits));
    let (mut tracker, mut tichu) = (Tracker::default(), 0u8);
    let (mut tricks, mut total, mut out) = ([0u32; 4], 0u32, Vec::<u8>::new());
    let mut done = false;
    for m in moves {
        assert!(!done, "a move after the Round ended");
        let (actor, window) = round.next_actor();
        let g = &round.game;
        let kind = if window { "bomb_window" } else { kind_of(g.public.pending) };
        let action = match m.action {
            Action::Play(c) if window => Action::Bomb(actor, c),
            a => a,
        };
        let m = &Move { action, tichu: m.tichu };
        rows.push(decision(g, actor, kind, Choice::Act(m.action)));
        if let Some(called) = m.tichu {
            rows.push(decision(g, actor, "tichu", Choice::Called(called)));
            if called {
                tichu |= 1 << actor;
                round.game.public.tichu |= 1 << actor;
            }
        }
        tracker.observe(kind, &m.action);
        // Who holds the Trick once this move is made.
        let leader = match m.action {
            Action::Play(c) if !c.is_single(DOG) => Some(actor),
            Action::Bomb(s, _) => Some(s),
            Action::Pass => round.game.public.trick.leader,
            // A Wish that ends the Round banks the last Trick without a winner telemetry
            // counts (as in the Python engine), and Dragon gives were counted already.
            _ => None,
        };
        let goes_out = match m.action {
            Action::Play(c) | Action::Bomb(_, c) => {
                round.game.public.pending == Pending::None && round.game.hands[actor as usize] == c.cards
            }
            _ => false,
        };
        done = round.apply(m.action);
        let p = &round.game.public;
        // A Trick is won when its leader's cards leave the table: the Trick is
        // cleared, or its Dragon waits to be given away.
        if let Some(winner) = leader {
            let cleared = p.trick.leader.is_none() || matches!(p.pending, Pending::Dragon { .. });
            if cleared && !matches!(m.action, Action::Dragon(_)) {
                tricks[winner as usize] += 1;
                total += 1;

            }
        }
        if !p.out_order.get().is_empty() {
            out = p.out_order.get().to_vec();
        } else if goes_out && !out.contains(&actor) {
            out.push(actor);
        }
    }
    let end = round.game.public.scores;
    let first = out.first().copied();
    let outcome = Outcome {
        totals: [end[0] - start[0], end[1] - start[1]],
        call_bonus: call_bonus(gbits, tichu, first),
        grand: seats(gbits),
        tichu: seats(tichu),
        out_order: out,
        tricks: Some((tricks, total)),
        wish_fulfilled: tracker.fulfilled,
        mahjong_played: has(tracker.played, MAHJONG),
        dragon_played: has(tracker.played, DRAGON),
    };
    (rows, outcome)
}

fn seats(bits: u8) -> Vec<u8> {
    (0..4).filter(|s| bits >> s & 1 == 1).collect()
}

fn call_bonus(grand: u8, tichu: u8, first: Option<u8>) -> [i32; 2] {
    let mut b = [0; 2];
    for s in 0..4u8 {
        let sign = if Some(s) == first { 1 } else { -1 };
        if tichu >> s & 1 == 1 {
            b[s as usize % 2] += 100 * sign;
        }
        if grand >> s & 1 == 1 {
            b[s as usize % 2] += 200 * sign;
        }
    }
    b
}

/// Record a human BSW Round from its replay (`drift_human.record_human_round`).
/// `prefixes` are the 8-card hands; `tichu_lines` are the seats with a Tichu
/// line, and `ergebnis` the Round's recorded score. None if it did not replay.
pub fn record_bsw(rec: &Recorded, r: &Replay, prefixes: [Cards; 4], ergebnis: [i32; 2],
                  tichu_callers: u8) -> Option<(Vec<Row>, Outcome)> {
    if r.failed.is_some() {
        return None;
    }
    let mut rows = Vec::new();
    for seat in 0..4u8 {
        let g = grand_state(prefixes, seat, rec.scores, 0);
        rows.push(decision(&g, seat, "grand", Choice::Called(rec.grand >> seat & 1 == 1)));
    }
    // The Tichu callers seen before a line: those whose call line came earlier.
    let tichu_before = |line: Option<usize>| -> u8 {
        let Some(at) = line else { return 0 };
        rec.lines[..at].iter().fold(0, |a, l| match l {
            crate::bsw::Line::Tichu(s) => a | 1 << s,
            _ => a,
        })
    };
    let mut tracker = Tracker::default();
    let mut asked = 0u8;
    for d in &r.decisions {
        let called = tichu_before(d.line);
        if let Action::Bomb(..) = d.action {
            // A taken Bomb Window: declines are not logged, so it is no row.
            tracker.observe("play", &d.action);
            continue;
        }
        let mut view = d.before.clone();
        view.public.grand = rec.grand;
        view.public.tichu = called;
        let kind = match d.kind {
            BswKind::Schupfen => "schupfen",
            BswKind::Wish => "wish",
            BswKind::Dragon => "dragon",
            BswKind::Play => "play",
        };
        let seat = d.seat;
        if kind == "play" && d.action != Action::Pass && asked >> seat & 1 == 0 && rec.grand >> seat & 1 == 0 {
            asked |= 1 << seat;
            let mut before_own = view.clone();
            before_own.public.tichu &= !(1 << seat);
            rows.push(decision(&before_own, seat, "tichu", Choice::Called(tichu_callers >> seat & 1 == 1)));
        }
        tracker.observe(kind, &d.action);
        rows.push(decision(&view, seat, kind, Choice::Act(d.action)));
    }
    // Seats in the order they emptied their 14-card Hand (bombs count).
    let mut played = [0u32; 4];
    let mut out = Vec::new();
    for l in &rec.lines {
        if let crate::bsw::Line::Play(s, cards) = *l {
            played[s as usize] += cards.count_ones();
            if played[s as usize] >= 14 && !out.contains(&s) {
                out.push(s);
            }
        }
    }
    let outcome = Outcome {
        totals: ergebnis,
        call_bonus: call_bonus(rec.grand, tichu_callers, out.first().copied()),
        grand: seats(rec.grand),
        tichu: seats(tichu_callers),
        out_order: out,
        tricks: None,
        wish_fulfilled: tracker.fulfilled,
        mahjong_played: has(tracker.played, MAHJONG),
        dragon_played: has(tracker.played, DRAGON),
    };
    Some((rows, outcome))
}
