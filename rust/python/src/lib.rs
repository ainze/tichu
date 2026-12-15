//! `tichu_rs`: the Rust engine for Python (ADR-0050). Load it through
//! `tichu_rust.load()`, which checks it was built from the code next to it.
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tichu_core::actions::{ACTION_SPACE_VERSION, PLAY_ACTIONS};
use tichu_core::cards::{iter, NO_CARD};
use tichu_core::codec::{decode, encode, state_bytes};
use tichu_core::engine::{Action, Game, Pending, Round as EngineRound};
use tichu_core::features::{featurize, FEATURES, FEATURIZER_VERSION};
use tichu_core::net::SparseInput;

/// One Round, for tests and tools. Actions are the 14-byte format of
/// `rust/parity/trace.py` (`trace.encode`).
#[pyclass(module = "tichu_rs")]
#[derive(Clone)]
struct Round {
    round: EngineRound,
    done: bool,
}

/// Every legal action of `seat`'s Decision, or an error when it is not its turn.
fn legal_actions(round: &EngineRound, seat: u8) -> Vec<Action> {
    let v = round.game.view(seat);
    match v.public.pending {
        Pending::None => {
            let mut plays = Vec::new();
            let pass = v.legal_plays(&mut plays);
            let window = v.public.is_bomb_window_seat(seat);
            let mut out: Vec<Action> = plays
                .into_iter()
                .map(|c| if window { Action::Bomb(seat, c) } else { Action::Play(c) })
                .collect();
            if pass {
                out.push(Action::Pass);
            }
            out
        }
        Pending::Wish(_) => std::iter::once(0).chain(2..=14).map(Action::Wish).collect(),
        Pending::Dragon { winner, .. } => [1, 3].map(|o| Action::Dragon((winner + o) % 4)).to_vec(),
        // 14 * 13 * 12 choices: checked, not listed.
        Pending::Schupfen(_) => Vec::new(),
    }
}

#[pymethods]
impl Round {
    /// Cards are bit sets over the 56 card slots (`card_slots.card_slot`).
    #[new]
    /// `grand` and `tichu` are seat bit sets of the calls made before the exchange.
    #[pyo3(signature = (hands, scores=(0, 0), grand=0, tichu=0))]
    fn new(hands: [u64; 4], scores: (i32, i32), grand: u8, tichu: u8) -> PyResult<Self> {
        if hands.iter().fold(0u64, |a, h| a | h).count_ones() != 56
            || hands.iter().map(|h| h.count_ones()).sum::<u32>() != 56
        {
            return Err(PyValueError::new_err("the four hands must hold each of the 56 cards once"));
        }
        let mut game = Game::at_schupfen(hands, [scores.0, scores.1], grand & 15);
        game.public.tichu = tichu & 15;
        Ok(Round { round: EngineRound::new(game), done: false })
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    /// (seat, whether it is asked in a Bomb Window).
    fn next_actor(&self) -> (u8, bool) {
        self.round.next_actor()
    }

    /// 0 = a Play Decision, 1 = Schupfen, 2 = the Dragon give, 3 = the Wish.
    fn pending(&self) -> u8 {
        match self.round.game.public.pending {
            Pending::None => 0,
            Pending::Schupfen(_) => 1,
            Pending::Dragon { .. } => 2,
            Pending::Wish(_) => 3,
        }
    }

    fn legal<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        let (seat, _) = self.round.next_actor();
        legal_actions(&self.round, seat).iter().map(|a| PyBytes::new(py, &encode(a))).collect()
    }

    /// The Feature Vector of `seat` (default: the next actor), seat to act included.
    #[pyo3(signature = (seat=None))]
    fn features<'py>(&self, py: Python<'py>, seat: Option<u8>) -> Bound<'py, PyArray1<f32>> {
        let seat = seat.unwrap_or(self.round.next_actor().0);
        let v = self.round.game.view(seat);
        let mut x = SparseInput::default();
        featurize(&v, v.public.current, &mut x);
        let mut dense = vec![0f32; FEATURES];
        for (i, val) in x.index.iter().zip(&x.value) {
            dense[*i as usize] += val;
        }
        dense.into_pyarray(py)
    }

    /// Apply the next actor's action. Raises ValueError on an illegal one.
    /// Returns whether the Round is over.
    fn apply(&mut self, action: &[u8]) -> PyResult<bool> {
        if self.done {
            return Err(PyValueError::new_err("the round is over"));
        }
        if action.len() != 14 || action[0] > 11 {
            return Err(PyValueError::new_err("an action is 14 bytes in the trace format"));
        }
        let (seat, _) = self.round.next_actor();
        let a = decode(action, seat);
        let ok = match self.round.game.public.pending {
            Pending::Schupfen(_) => match a {
                Action::Schupfen(c) => {
                    let hand = self.round.game.hands[seat as usize];
                    c.iter().all(|x| *x != NO_CARD && *x < 56 && hand >> x & 1 == 1)
                        && c[0] != c[1] && c[1] != c[2] && c[0] != c[2]
                }
                _ => false,
            },
            _ => legal_actions(&self.round, seat).contains(&a),
        };
        if !ok {
            return Err(PyValueError::new_err(format!("seat {seat} may not play {a:?} now")));
        }
        self.done = self.round.apply(a);
        Ok(self.done)
    }

    /// A bomb by any seat while a trick is open, outside a Bomb Window: recorded
    /// human Rounds do this. Raises ValueError unless the seat holds the bomb and
    /// it beats the top.
    fn interrupt(&mut self, action: &[u8]) -> PyResult<bool> {
        if self.done || action.len() != 14 || action[0] > 7 || action[4] != 1 {
            return Err(PyValueError::new_err("an out-of-turn bomb, in the trace format"));
        }
        let cards = u64::from_le_bytes(action[6..14].try_into().unwrap());
        let seat = (0..4u8).find(|s| self.round.game.hands[*s as usize] & cards == cards && cards != 0);
        let Some(seat) = seat else {
            return Err(PyValueError::new_err("nobody holds that bomb"));
        };
        let a = decode(action, seat);
        let Action::Bomb(_, c) = a else { unreachable!() };
        let p = &self.round.game.public;
        let beats = p.trick.top.as_ref().is_some_and(|top| c.beats(top));
        if p.pending != Pending::None || !beats {
            return Err(PyValueError::new_err(format!("seat {seat} may not bomb with {a:?} now")));
        }
        self.done = self.round.interrupt(a);
        Ok(self.done)
    }

    /// `seat` calls Tichu (the driver asks at its first non-Pass Play).
    fn call_tichu(&mut self, seat: u8) -> PyResult<()> {
        if seat > 3 {
            return Err(PyValueError::new_err("no such seat"));
        }
        self.round.game.public.tichu |= 1 << seat;
        Ok(())
    }

    #[getter]
    fn done(&self) -> bool {
        self.done
    }

    /// Game score, this Round's points included (scored once it is over).
    #[getter]
    fn scores(&self) -> (i32, i32) {
        let s = self.round.game.public.scores;
        (s[0], s[1])
    }

    #[getter]
    fn hands(&self) -> [u64; 4] {
        self.round.game.hands
    }

    /// Everything the parity trace compares, as `trace.state_bytes` writes it.
    fn state_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &state_bytes(&self.round.game))
    }

    /// crc32 of everything the parity trace compares (`trace.state_bytes`).
    fn checksum(&self) -> u32 {
        crc32fast::hash(&state_bytes(&self.round.game))
    }
}

/// The cards of a bit set, for tests.
#[pyfunction]
fn cards_of(bits: u64) -> Vec<u8> {
    iter(bits).collect()
}

#[pymodule]
fn tichu_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FEATURIZER_VERSION", FEATURIZER_VERSION)?;
    m.add("ACTION_SPACE_VERSION", ACTION_SPACE_VERSION)?;
    m.add("FEATURES", FEATURES)?;
    m.add("PLAY_ACTIONS", PLAY_ACTIONS)?;
    m.add("SOURCE_HASH", env!("TICHU_SOURCE_HASH"))?;
    m.add_class::<Round>()?;
    m.add_function(wrap_pyfunction!(cards_of, m)?)?;
    Ok(())
}
