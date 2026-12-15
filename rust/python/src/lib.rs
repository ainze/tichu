//! `tichu_rs`: the Rust engine for Python (ADR-0050). Load it through
//! `tichu_rust.load()`, which checks it was built from the code next to it.
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::types::PyTuple;
use tichu_core::net::Head;
use tichu_core::table::{Ask, Net, TableRound};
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
#[pyclass(module = "tichu_rs", skip_from_py_object)]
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

/// Many Rounds played at once by nets in Python (ADR-0050 phase 3): see
/// `tichu_core::table` and `tichu_eval.rust_match`.
#[pyclass(module = "tichu_rs", skip_from_py_object)]
struct Table {
    rounds: Vec<TableRound>,
    pending: Vec<Option<Ask>>,
    /// The rows of each group the last `asks` handed out.
    groups: Vec<(Net, Vec<usize>)>,
}

const NETS: [(Net, &str); 4] =
    [(Net::Grand, "grand"), (Net::Schupfen, "schupfen"), (Net::Tichu, "tichu"), (Net::Policy, "policy")];

#[pymethods]
impl Table {
    /// One Round per entry: the four 14-card hands and their first 8 cards as bit
    /// sets, the game score at its start, and the agent (an id of the caller's)
    /// in each seat.
    #[new]
    fn new(hands: Vec<[u64; 4]>, prefixes: Vec<[u64; 4]>, scores: Vec<(i32, i32)>, agents: Vec<[u8; 4]>) -> PyResult<Self> {
        let n = hands.len();
        if prefixes.len() != n || scores.len() != n || agents.len() != n {
            return Err(PyValueError::new_err("hands, prefixes, scores and agents need one entry per Round"));
        }
        for (h, p) in hands.iter().zip(&prefixes) {
            if h.iter().fold(0u64, |a, x| a | x).count_ones() != 56
                || (0..4).any(|s| h[s].count_ones() != 14 || p[s].count_ones() != 8 || p[s] & !h[s] != 0)
            {
                return Err(PyValueError::new_err("each Round needs 4 hands of 14 cards and 8-card prefixes of them"));
            }
        }
        let mut rounds: Vec<TableRound> = (0..n)
            .map(|i| TableRound::new(hands[i], prefixes[i], [scores[i].0, scores[i].1], agents[i]))
            .collect();
        let pending = rounds.iter_mut().enumerate().map(|(i, r)| r.advance(i)).collect();
        Ok(Table { rounds, pending, groups: Vec::new() })
    }

    /// The Decisions waiting for a net, as a list of (net, agent, rounds,
    /// features[B, FEATURES], mask[B, PLAY_ACTIONS] or None); `net` is "grand",
    /// "schupfen", "tichu" or "policy". The mask is the legal plays the policy
    /// trunk takes (zeros for a Wish or Dragon Decision). Empty when every Round
    /// is over.
    fn asks<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let mut by: std::collections::BTreeMap<(Net, u8), Vec<usize>> = Default::default();
        for (i, a) in self.pending.iter().enumerate() {
            if let Some(a) = a {
                by.entry((a.net, a.agent)).or_default().push(i);
            }
        }
        self.groups.clear();
        let mut out = Vec::new();
        for ((net, agent), rows) in by {
            let mut x = Array2::<f32>::zeros((rows.len(), FEATURES));
            let mut mask = (net == Net::Policy).then(|| Array2::<f32>::zeros((rows.len(), PLAY_ACTIONS)));
            for (r, i) in rows.iter().enumerate() {
                let input = &self.pending[*i].as_ref().unwrap().input;
                for (k, v) in input.index.iter().zip(&input.value) {
                    let k = *k as usize;
                    if k < FEATURES {
                        x[[r, k]] += v;
                    } else if let Some(m) = mask.as_mut() {
                        m[[r, k - FEATURES]] = *v;
                    }
                }
            }
            let name = NETS.iter().find(|n| n.0 == net).unwrap().1;
            let rounds = PyArray1::from_vec(py, rows.iter().map(|i| *i as u32).collect());
            let mask = match mask {
                Some(m) => m.into_pyarray(py).into_any(),
                None => py.None().into_bound(py),
            };
            out.push(PyTuple::new(py, [
                name.into_pyobject(py)?.into_any(),
                agent.into_pyobject(py)?.into_any(),
                rounds.into_any(),
                x.into_pyarray(py).into_any(),
                mask,
            ])?);
            self.groups.push((net, rows));
        }
        Ok(out)
    }

    /// `asks` with what a learner records besides the net input: a list of dicts
    /// with keys net, agent, rounds, seats, window (bool[B]), head (u8[B]: 0 play,
    /// 1 wish, 2 Dragon; policy only), features, mask (the trunk mask, policy
    /// only), legal (bool[B, PLAY_ACTIONS]: the Intents to sample from, the Pass
    /// included in a Bomb Window; play rows only, else all False) and hands
    /// (u64[B, 4]: every seat's cards, for a perfect-information critic).
    fn asks_full<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        let plain = self.asks(py)?;
        let mut out = Vec::new();
        for (g, t) in plain.iter().enumerate() {
            let d = pyo3::types::PyDict::new(py);
            for (k, key) in ["net", "agent", "rounds", "features", "mask"].iter().enumerate() {
                d.set_item(key, t.get_item(k)?)?;
            }
            let (net, rows) = &self.groups[g];
            let b = rows.len();
            let mut seats = Vec::with_capacity(b);
            let mut window = Vec::with_capacity(b);
            let mut head = Vec::with_capacity(b);
            let mut legal = Array2::<bool>::from_elem((b, PLAY_ACTIONS), false);
            let mut hands = Array2::<u64>::zeros((b, 4));
            for (r, i) in rows.iter().enumerate() {
                let a = self.pending[*i].as_ref().unwrap();
                seats.push(a.seat);
                window.push(a.window);
                let h = self.rounds[*i].hands_now();
                for s in 0..4 {
                    hands[[r, s]] = h[s];
                }
                if *net == Net::Policy {
                    let hd = self.rounds[*i].policy_head();
                    head.push(hd as u8);
                    if hd == Head::Play {
                        for w in self.rounds[*i].policy_options() {
                            legal[[r, *w as usize]] = true;
                        }
                    }
                }
            }
            d.set_item("seats", PyArray1::from_vec(py, seats))?;
            d.set_item("window", PyArray1::from_vec(py, window))?;
            d.set_item("head", PyArray1::from_vec(py, head))?;
            d.set_item("legal", legal.into_pyarray(py))?;
            d.set_item("hands", hands.into_pyarray(py))?;
            out.push(d);
        }
        Ok(out)
    }

    /// Answers to the last `asks` as choices made in Python, one int array per
    /// group: [B] for the policy (the index in its head) and the Calls (0 / 1),
    /// [B, 3] card slots for Schupfen. ValueError on an illegal choice.
    fn answer_choices(&mut self, answers: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        if answers.len() != self.groups.len() {
            return Err(PyValueError::new_err("one answer per group of the last asks()"));
        }
        let groups = std::mem::take(&mut self.groups);
        for ((net, rows), ans) in groups.iter().zip(answers) {
            let a: numpy::PyReadonlyArrayDyn<i64> = ans.extract()?;
            let a = a.as_array();
            if a.shape()[0] != rows.len() {
                return Err(PyValueError::new_err("an answer needs one row per asked Round"));
            }
            for (r, i) in rows.iter().enumerate() {
                let choice: Vec<i64> = if a.ndim() == 1 { vec![a[[r]]] } else {
                    (0..a.shape()[1]).map(|k| a[[r, k]]).collect()
                };
                self.pending[*i] = self.rounds[*i]
                    .answer_choice(*i, *net, &choice)
                    .map_err(|e| PyValueError::new_err(format!("Round {i}: {e}")))?;
            }
        }
        Ok(())
    }

    /// The nets' answers to the last `asks`, one per group in order: the logits
    /// array, or for "policy" a tuple (play[B, 1809], wish[B, 14], dragon[B, 2]).
    fn answer(&mut self, answers: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        if answers.len() != self.groups.len() {
            return Err(PyValueError::new_err("one answer per group of the last asks()"));
        }
        let groups = std::mem::take(&mut self.groups);
        for ((net, rows), ans) in groups.iter().zip(answers) {
            let arrays: Vec<PyReadonlyArray2<f32>> = if *net == Net::Policy {
                let t: (PyReadonlyArray2<f32>, PyReadonlyArray2<f32>, PyReadonlyArray2<f32>) = ans.extract()?;
                vec![t.0, t.1, t.2]
            } else {
                vec![ans.extract()?]
            };
            let views: Vec<_> = arrays.iter().map(|a| a.as_array()).collect();
            for v in &views {
                if v.nrows() != rows.len() {
                    return Err(PyValueError::new_err("an answer needs one row per asked Round"));
                }
            }
            for (r, i) in rows.iter().enumerate() {
                let which = if *net == Net::Policy {
                    match self.rounds[*i].policy_head() {
                        Head::Play => 0,
                        Head::Wish => 1,
                        Head::Dragon => 2,
                    }
                } else {
                    0
                };
                let row = views[which].row(r);
                let row = row.as_slice().map(|s| s.to_vec()).unwrap_or_else(|| row.to_vec());
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(PyValueError::new_err("non-finite logits"));
                }
                self.pending[*i] = self.rounds[*i].answer(*i, *net, &row);
            }
        }
        Ok(())
    }

    /// The Decisions of Round `i` in order, for checks: (seat, action in the
    /// trace format), or (seat, "grand" / "tichu", called) for a Call.
    fn log<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        use tichu_core::table::Logged;
        let r = self.rounds.get(i).ok_or_else(|| PyValueError::new_err("no such Round"))?;
        r.log.iter().map(|e| match e {
            Logged::Move(seat, a) => PyTuple::new(py, [seat.into_pyobject(py)?.into_any(), PyBytes::new(py, &encode(a)).into_any()]),
            Logged::Call { seat, grand, called } => PyTuple::new(py, [
                seat.into_pyobject(py)?.into_any(),
                (if *grand { "grand" } else { "tichu" }).into_pyobject(py)?.into_any(),
                pyo3::types::PyBool::new(py, *called).to_owned().into_any(),
            ]),
        }).collect()
    }

    /// How many Rounds are still being played.
    fn unfinished(&self) -> usize {
        self.rounds.iter().filter(|r| !r.done()).count()
    }

    /// Per Round: [total team 0, total team 1, call bonus team 0, call bonus team 1],
    /// the game score change and the Calls' part of it.
    fn outcomes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let mut out = Array2::<i32>::zeros((self.rounds.len(), 4));
        for (i, r) in self.rounds.iter().enumerate() {
            let o = r.outcome().ok_or_else(|| PyValueError::new_err("a Round is not over"))?;
            out[[i, 0]] = o.total[0];
            out[[i, 1]] = o.total[1];
            out[[i, 2]] = o.bonus[0];
            out[[i, 3]] = o.bonus[1];
        }
        Ok(out.into_pyarray(py))
    }
}

/// Replay recorded BSW Rounds (`tichu_core::bsw`, the port of
/// `bsw.replay.replay_round`) and return every stepped Decision as a training row.
///
/// A Round is (hands [4 bit sets], start scores (team 0, team 1), Grand callers
/// bits, pre-exchange Tichu callers bits, Schupfen submissions [(next, partner,
/// previous) card slots], lines [(code, seat, cards bits, arg)]) with codes 0 Tichu,
/// 1 Grand, 2 Pass, 3 Play, 4 Wish (arg = rank, 0 = none), 5 Dragon (arg = target,
/// -1 = not logged).
///
/// Per Round: a str saying why it failed, or a dict: kind u8[n] (0 Play or Pass,
/// 1 Wish, 2 Dragon, 3 Schupfen), seat u8[n], target i32[n] (the head's index;
/// -1 outside the Action Space or for Schupfen), features f32[n, FEATURES] (the
/// seat's Feature Vector before the Decision), mask bool[n, PLAY_ACTIONS] (legal
/// Intents of a Play row: on turn every legal play and the Pass, out of turn the
/// bombs it may drop; other rows all False) and scores (the game score at the end).
#[pyfunction]
fn replay_bsw<'py>(py: Python<'py>, rounds: Vec<(
    [u64; 4], (i32, i32), u8, u8, Vec<(u8, u8, u8)>, Vec<(u8, u8, u64, i16)>,
)>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    use tichu_core::actions::{play_index, PASS_INDEX};
    use tichu_core::bsw::{bomb_interrupts, replay, Kind, Line, Recorded};
    let mut out = Vec::with_capacity(rounds.len());
    for (hands, scores, grand, tichu, schupfen, lines) in rounds {
        if hands.iter().any(|h| *h >> 56 != 0) {
            return Err(PyValueError::new_err("hands are 56-bit card sets"));
        }
        let mut parsed = Vec::with_capacity(lines.len());
        for (code, seat, cards, arg) in lines {
            if seat > 3 {
                return Err(PyValueError::new_err("a seat is 0..3"));
            }
            parsed.push(match code {
                0 => Line::Tichu(seat),
                1 => Line::Grand(seat),
                2 => Line::Pass(seat),
                3 => Line::Play(seat, cards),
                4 => Line::Wish(seat, arg.clamp(0, 255) as u8),
                5 => Line::Dragon(seat, (arg >= 0).then_some(arg.min(255) as u8)),
                _ => return Err(PyValueError::new_err(format!("unknown line code {code}"))),
            });
        }
        let rec = Recorded {
            hands,
            scores: [scores.0, scores.1],
            grand,
            tichu,
            schupfen: schupfen.iter().map(|(a, b, c)| [*a, *b, *c]).collect(),
            lines: parsed,
        };
        let r = replay(&rec);
        if let Some((at, why)) = r.failed {
            let at = at.map_or("the exchange".to_string(), |i| format!("line {i}"));
            out.push(pyo3::types::PyString::new(py, &format!("{at}: {why}")).into_any());
            continue;
        }
        let n = r.decisions.len();
        let mut kind = Vec::with_capacity(n);
        let mut seat = Vec::with_capacity(n);
        let mut target = Vec::with_capacity(n);
        let mut features = Array2::<f32>::zeros((n, FEATURES));
        let mut mask = Array2::<bool>::from_elem((n, PLAY_ACTIONS), false);
        let mut x = SparseInput::default();
        let mut combos = Vec::new();
        for (i, d) in r.decisions.iter().enumerate() {
            let g = &d.before;
            let v = g.view(d.seat);
            featurize(&v, g.public.current, &mut x);
            for (k, val) in x.index.iter().zip(&x.value) {
                features[[i, *k as usize]] += val;
            }
            seat.push(d.seat);
            kind.push(match d.kind { Kind::Play => 0u8, Kind::Wish => 1, Kind::Dragon => 2, Kind::Schupfen => 3 });
            target.push(match d.action {
                Action::Pass => PASS_INDEX as i32,
                Action::Play(c) | Action::Bomb(_, c) => play_index(&c).map_or(-1, |i| i as i32),
                Action::Wish(r) => if r == 0 { 0 } else { r as i32 - 1 },
                Action::Dragon(t) => match g.public.pending {
                    Pending::Dragon { winner, .. } => if t == (winner + 3) % 4 { 0 } else { 1 },
                    _ => -1,
                },
                Action::Schupfen(_) => -1,
            });
            if d.kind == Kind::Play {
                let mut set = |c: &tichu_core::cards::Combo| {
                    if let Some(k) = play_index(c) {
                        mask[[i, k as usize]] = true;
                    }
                };
                if g.public.is_bomb_window_seat(d.seat) {
                    bomb_interrupts(g, d.seat).iter().for_each(&mut set);
                } else {
                    let p = &g.public;
                    let pass = tichu_core::cards::legal_plays(
                        g.hands[p.current as usize], p.trick.top.as_ref(), p.wish, &mut combos);
                    combos.iter().for_each(&mut set);
                    if pass {
                        mask[[i, PASS_INDEX as usize]] = true;
                    }
                }
            }
        }
        let end = r.end.expect("a replay that did not fail ends");
        let d = pyo3::types::PyDict::new(py);
        d.set_item("kind", PyArray1::from_vec(py, kind))?;
        d.set_item("seat", PyArray1::from_vec(py, seat))?;
        d.set_item("target", PyArray1::from_vec(py, target))?;
        d.set_item("features", features.into_pyarray(py))?;
        d.set_item("mask", mask.into_pyarray(py))?;
        d.set_item("scores", (end.public.scores[0], end.public.scores[1]))?;
        out.push(d.into_any());
    }
    Ok(out)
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
    m.add_class::<Table>()?;
    m.add_function(wrap_pyfunction!(cards_of, m)?)?;
    m.add_function(wrap_pyfunction!(replay_bsw, m)?)?;
    Ok(())
}
