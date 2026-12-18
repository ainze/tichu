//! The lenient replay of recorded BSW Rounds: a port of `tichu_training.bsw.replay`.
//!
//! BSW logs leave out passes, Dragon gives and Wish declines, log passes that are
//! no Decision, and record bombs out of turn. The replay fills these in the way the
//! Python replay does, line for line, so both turn one log into the same Decisions
//! at the same states (ADR-0050 phase 5).

use crate::cards::*;
use crate::actions::{play_index, PASS_INDEX};
use crate::engine::{Action, Game, Pending};

/// One line of a recorded Round after the exchange.
#[derive(Clone, Copy, Debug)]
pub enum Line {
    Tichu(u8),
    Grand(u8),
    Pass(u8),
    Play(u8, Cards),
    /// 0 = no wish, else the rank.
    Wish(u8, u8),
    /// The seat logged as giving, and the seat it gives to (None = not logged).
    Dragon(u8, Option<u8>),
}

/// A recorded Round as the parser reads it.
#[derive(Clone, Debug)]
pub struct Recorded {
    pub hands: [Cards; 4],
    /// The game score at the start of the Round.
    pub scores: [i32; 2],
    pub grand: u8,
    /// Tichu calls certainly made before the exchange.
    pub tichu: u8,
    /// Schupfen submissions in log order: the cards to the next seat, the partner
    /// and the previous seat.
    pub schupfen: Vec<[u8; 3]>,
    pub lines: Vec<Line>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Schupfen,
    /// A Play or a Pass, on turn or a bomb out of turn.
    Play,
    Wish,
    Dragon,
}

/// A Decision the replay stepped, with the state it was made at.
#[derive(Clone, Debug)]
pub struct Decision {
    pub kind: Kind,
    /// The seat the log names (for a Wish decline the replay adds: the wisher).
    pub seat: u8,
    pub action: Action,
    pub before: Game,
    /// The line the Decision answers (None for the exchange). A Wish decline the
    /// replay adds sits before this line and is `synthetic`.
    pub line: Option<usize>,
    pub synthetic: bool,
}

impl Decision {
    /// The training target: for a Play the Action Index (-1 for a shape the
    /// Action Space cannot hold), for a Wish 0 (none) or rank - 1, for a Dragon
    /// give 0 (the winner's left opponent) or 1; -1 for Schupfen.
    pub fn target(&self) -> i32 {
        match self.action {
            Action::Pass => PASS_INDEX as i32,
            Action::Play(c) | Action::Bomb(_, c) => play_index(&c).map_or(-1, |i| i as i32),
            Action::Wish(r) => if r == 0 { 0 } else { r as i32 - 1 },
            Action::Dragon(t) => match self.before.public.pending {
                Pending::Dragon { winner, .. } => if t == (winner + 3) % 4 { 0 } else { 1 },
                _ => -1,
            },
            Action::Schupfen(_) => -1,
        }
    }

    /// The Action Indexes a Play Decision could have chosen: on turn every legal
    /// play and the Pass, at a Bomb Window the bombs the seat may drop.
    pub fn play_mask(&self, combos: &mut Vec<Combo>, mut set: impl FnMut(usize)) {
        let g = &self.before;
        let mut add = |c: &Combo| {
            if let Some(k) = play_index(c) {
                set(k as usize);
            }
        };
        if g.public.is_bomb_window_seat(self.seat) {
            bomb_interrupts(g, self.seat).iter().for_each(&mut add);
        } else {
            let p = &g.public;
            let pass = legal_plays(g.hands[p.current as usize], p.trick.top.as_ref(), p.wish, combos);
            combos.iter().for_each(&mut add);
            if pass {
                set(PASS_INDEX as usize);
            }
        }
    }
}

#[derive(Debug, Default)]
pub struct Replay {
    pub decisions: Vec<Decision>,
    /// The state at the end, or None when a line could not be replayed.
    pub end: Option<Game>,
    /// The line that failed (an index into `lines`, or None for the exchange) and why.
    pub failed: Option<(Option<usize>, String)>,
    pub steps: usize,
}

/// The current seat's legal plays, and whether it may pass: `legality.legal_actions`
/// with nothing pending.
fn on_turn(g: &Game) -> (Vec<Combo>, bool) {
    let p = &g.public;
    let mut out = Vec::new();
    let pass = legal_plays(g.hands[p.current as usize], p.trick.top.as_ref(), p.wish, &mut out);
    (out, pass)
}

fn pass_legal(g: &Game, done: bool) -> bool {
    !done && g.public.pending == Pending::None && on_turn(g).1
}

/// `legality.legal_bomb_interrupts`: the bombs `seat` may drop out of turn now.
pub fn bomb_interrupts(g: &Game, seat: u8) -> Vec<Combo> {
    let p = &g.public;
    let mut out = Vec::new();
    if p.pending != Pending::None || !p.is_bomb_window_seat(seat) {
        return out;
    }
    let Some(top) = &p.trick.top else { return out };
    bombs(g.hands[seat as usize], &mut out);
    out.retain(|b| b.beats(top));
    out
}

struct Run {
    g: Game,
    done: bool,
    r: Replay,
}

impl Run {
    fn step(&mut self, a: Action) {
        self.done |= self.g.step(a);
        self.r.steps += 1;
    }

    fn record(&mut self, kind: Kind, seat: u8, action: Action, before: Game, line: Option<usize>, synthetic: bool) {
        self.r.decisions.push(Decision { kind, seat, action, before, line, synthetic });
    }

    /// `_sync_for`: steps (Passes, Wish declines) that bring the state to one
    /// where `line` applies; the state is left as it was when that fails.
    fn sync(&mut self, line: &Line) {
        let satisfied = |g: &Game| match line {
            Line::Play(seat, _) => g.public.current == *seat && g.public.pending == Pending::None,
            Line::Dragon(..) => matches!(g.public.pending, Pending::Dragon { .. }),
            _ => true,
        };
        if satisfied(&self.g) {
            return;
        }
        let (mut g, mut done, mut n) = (self.g.clone(), self.done, 0);
        while !satisfied(&g) {
            if n >= 4 {
                return;
            }
            let a = if matches!(g.public.pending, Pending::Wish(_)) {
                Action::Wish(0)
            } else if pass_legal(&g, done) {
                Action::Pass
            } else {
                return;
            };
            done |= g.step(a);
            n += 1;
        }
        (self.g, self.done) = (g, done);
        self.r.steps += n;
    }
}

/// Replay `rec` as `bsw.replay.replay_round` does.
pub fn replay(rec: &Recorded) -> Replay {
    let mut g = Game::at_schupfen(rec.hands, rec.scores, rec.grand);
    g.public.tichu = rec.tichu;
    let mut run = Run { g, done: false, r: Replay::default() };
    let fail = |mut run: Run, at: Option<usize>, why: &str| {
        run.r.failed = Some((at, why.to_string()));
        run.r
    };

    for cards in &rec.schupfen {
        let seat = run.g.public.current;
        let hand = run.g.hands[seat as usize];
        let ok = matches!(run.g.public.pending, Pending::Schupfen(_))
            && cards.iter().all(|c| *c < 56 && hand >> c & 1 == 1)
            && cards[0] != cards[1] && cards[1] != cards[2] && cards[0] != cards[2];
        if !ok {
            return fail(run, None, "schupfen submission not legal");
        }
        let before = run.g.clone();
        run.step(Action::Schupfen(*cards));
        run.record(Kind::Schupfen, seat, Action::Schupfen(*cards), before, None, false);
    }

    // The state before the last Pass that closed a trick, while only call lines
    // and filled-in steps followed it: a bomb logged now is a final-pass bomb.
    let mut pre_close: Option<Game> = None;
    for (at, line) in rec.lines.iter().enumerate() {
        match *line {
            Line::Tichu(seat) => {
                run.g.public.tichu |= 1 << seat;
                continue;
            }
            Line::Grand(_) => continue,
            _ => {}
        }
        // A Wish not logged before the next line: the wisher declined.
        if let (Pending::Wish(wisher), false) = (run.g.public.pending, matches!(line, Line::Wish(..))) {
            let before = run.g.clone();
            run.record(Kind::Wish, wisher, Action::Wish(0), before, Some(at), true);
            run.step(Action::Wish(0));
        }
        // A Pass that is no Decision: not this seat's turn, or no Pass allowed.
        if let Line::Pass(seat) = *line {
            if seat != run.g.public.current || !pass_legal(&run.g, run.done) {
                continue;
            }
        }
        // A Dragon give not logged: to the winner's left opponent.
        if !matches!(line, Line::Dragon(..)) {
            while let Pending::Dragon { winner, .. } = run.g.public.pending {
                run.step(Action::Dragon((winner + 3) % 4));
            }
        }
        run.sync(line);

        if let Line::Play(seat, cards) = *line {
            if seat != run.g.public.current {
                if run.g.public.trick.top.is_none() {
                    if let Some(pc) = &pre_close {
                        if let Some((closing, seats)) = pc.final_pass_window() {
                            if seats.contains(&seat) {
                                let tichu = run.g.public.tichu;
                                run.g = closing;
                                run.g.public.tichu = tichu;
                            }
                        }
                    }
                }
                pre_close = None;
                let Some(bomb) = bomb_interrupts(&run.g, seat).into_iter().find(|b| b.cards == cards)
                else {
                    return fail(run, Some(at), "out-of-turn play is not a legal bomb interrupt");
                };
                let before = run.g.clone();
                run.step(Action::Bomb(seat, bomb));
                run.record(Kind::Play, seat, Action::Bomb(seat, bomb), before, Some(at), false);
                continue;
            }
        }

        let (kind, seat, action) = match *line {
            Line::Pass(seat) => (Kind::Play, seat, Action::Pass),
            Line::Wish(seat, rank) => {
                if !matches!(run.g.public.pending, Pending::Wish(_)) || run.done
                    || !(rank == 0 || (2..=14).contains(&rank))
                {
                    return fail(run, Some(at), "engine action not in legal set");
                }
                (Kind::Wish, seat, Action::Wish(rank))
            }
            Line::Dragon(seat, target) => {
                let Some(target) = target else {
                    return fail(run, Some(at), "dragon_give without target");
                };
                match run.g.public.pending {
                    Pending::Dragon { winner, .. } if !run.done && target < 4 && target % 2 != winner % 2 => {}
                    _ => return fail(run, Some(at), "engine action not in legal set"),
                }
                (Kind::Dragon, seat, Action::Dragon(target))
            }
            Line::Play(seat, cards) => {
                if run.g.public.pending != Pending::None || run.done {
                    return fail(run, Some(at), "no legal combination matches");
                }
                let mut matches: Vec<Combo> =
                    on_turn(&run.g).0.into_iter().filter(|c| c.cards == cards).collect();
                // Several readings of one set of cards (where the Phoenix stands):
                // the lowest rank.
                matches.sort_by_key(|c| c.rank);
                let Some(c) = matches.first() else {
                    return fail(run, Some(at), "no legal combination matches");
                };
                (Kind::Play, seat, Action::Play(*c))
            }
            Line::Tichu(_) | Line::Grand(_) => unreachable!(),
        };
        let before = run.g.clone();
        run.step(action);
        let closed = action == Action::Pass
            && before.public.trick.top.is_some()
            && (run.g.public.trick.top.is_none() || matches!(run.g.public.pending, Pending::Dragon { .. }));
        run.record(kind, seat, action, before, Some(at), false);
        pre_close = if closed { run.r.decisions.last().map(|d| d.before.clone()) } else { None };
    }
    if matches!(run.g.public.pending, Pending::Wish(_)) {
        run.step(Action::Wish(0));
    }
    run.r.end = Some(run.g);
    run.r
}
