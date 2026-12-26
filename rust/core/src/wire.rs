//! The JSON of `/act` and `/call`: a port of `tichu_inference.codec`.

use crate::cards::*;
use crate::engine::{Action, OutOrder, Pending, Public, View};
use serde_json::{json, Value};

/// A decoded `private_state`.
pub struct Observation {
    pub seat: u8,
    pub hand: Cards,
    pub public: Public,
    pub received: [u8; 3],
    pub given: [u8; 3],
}

impl Observation {
    pub fn view(&self) -> View<'_> {
        View {
            seat: self.seat,
            hand: self.hand,
            public: &self.public,
            received: self.received,
            given: self.given,
        }
    }
}

type Result<T> = std::result::Result<T, String>;

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key).ok_or_else(|| format!("missing '{key}'"))
}

fn int(v: &Value) -> Result<i32> {
    let n = v.as_i64().or_else(|| v.as_f64().filter(|x| x.fract() == 0.0).map(|x| x as i64));
    n.and_then(|n| n.try_into().ok()).ok_or_else(|| format!("expected a whole number, got {v}"))
}

fn list(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().ok_or_else(|| format!("expected a list, got {v}"))
}

fn in_range(v: &Value, what: &str, max: i32) -> Result<u8> {
    let n = int(v)?;
    if (0..=max).contains(&n) { Ok(n as u8) } else { Err(format!("{what} out of range: {n}")) }
}

fn card(v: &Value) -> Result<u8> {
    in_range(v, "card", 55)
}

fn seat(v: &Value) -> Result<u8> {
    in_range(v, "seat", 3)
}

/// Distinct cards.
fn cards(v: &Value) -> Result<Cards> {
    list(v)?.iter().try_fold(0, |m, c| {
        let c = card(c)?;
        if m >> c & 1 == 1 { Err(format!("card {c} appears twice")) } else { Ok(m | 1 << c) }
    })
}

fn seats(v: Option<&Value>) -> Result<u8> {
    match v {
        None => Ok(0),
        Some(v) => list(v)?.iter().try_fold(0, |m, s| Ok(m | 1 << seat(s)?)),
    }
}

/// Exactly N numbers; zeros when the key is absent.
fn ints<const N: usize>(v: &Value, key: &str) -> Result<[i32; N]> {
    let Some(v) = v.get(key) else { return Ok([0; N]) };
    row(v).map_err(|e| format!("{key}: {e}"))
}

fn row<const N: usize>(v: &Value) -> Result<[i32; N]> {
    let got = list(v)?.iter().map(int).collect::<Result<Vec<_>>>()?;
    got.try_into().map_err(|g: Vec<_>| format!("expected {N} numbers, got {}", g.len()))
}

/// A row of N numbers per seat; zeros when the key is absent.
fn rows<const N: usize>(v: &Value, key: &str) -> Result<[[i32; N]; 4]> {
    let Some(v) = v.get(key) else { return Ok([[0; N]; 4]) };
    let got = list(v)?.iter().map(row).collect::<Result<Vec<_>>>().map_err(|e| format!("{key}: {e}"))?;
    got.try_into().map_err(|_| format!("{key}: expected a row per seat"))
}

fn slots(v: Option<&Value>) -> Result<[u8; 3]> {
    let Some(v) = v else { return Ok([NO_CARD; 3]) };
    let got = list(v)?
        .iter()
        .map(|c| if c.is_null() { Ok(NO_CARD) } else { card(c) })
        .collect::<Result<Vec<_>>>()?;
    got.try_into().map_err(|_| "expected three exchange cards".to_string())
}

/// The lowest rank of `cards` that has natural ones.
fn low_rank(cards: Cards) -> Result<u8> {
    (2..=14).find(|r| of_rank(cards, *r) != 0).ok_or_else(|| "a combination without a rank".into())
}

pub fn combo_from_json(v: &Value) -> Result<Combo> {
    let kind = field(v, "kind")?.as_str().unwrap_or("");
    let same = |kind, n: u32| -> Result<Combo> {
        let cards = cards(field(v, "cards")?)?;
        let rank = low_rank(cards)?;
        let natural = of_rank(cards, rank).count_ones() + (cards >> PHOENIX & 1) as u32;
        if cards.count_ones() != n || natural != n {
            return Err(format!("not {n} cards of one rank"));
        }
        Ok(Combo { kind, rank, len: 0, aux: 0, cards })
    };
    let run = |kind, phoenix_as: u8| -> Result<Combo> {
        let cards = cards(field(v, "cards")?)?;
        let len = cards.count_ones() as u8;
        if !(5..=14).contains(&len) {
            return Err("a straight has 5 to 14 cards".into());
        }
        let low = if cards >> MAHJONG & 1 == 1 { 1 } else { low_rank(cards)? };
        let rank = if phoenix_as == 0 { low } else { low.min(phoenix_as) };
        Ok(Combo { kind, rank, len, aux: phoenix_as, cards })
    };
    match kind {
        "Single" => {
            let c = Combo::single(card(field(v, "card")?)?);
            match v.get("as_rank").and_then(Value::as_f64) {
                Some(r) if (0.0..=25.5).contains(&r) => Ok(Combo { rank: (2.0 * r) as u8, aux: 1, ..c }),
                Some(r) => Err(format!("as_rank out of range: {r}")),
                None => Ok(c),
            }
        }
        "Pair" => same(Kind::Pair, 2),
        "Triple" => same(Kind::Triple, 3),
        "FourOfAKindBomb" => same(Kind::FourBomb, 4),
        "FullHouse" => {
            let (t, p) = (combo_from_json(field(v, "triple")?)?, combo_from_json(field(v, "pair")?)?);
            if t.kind != Kind::Triple || p.kind != Kind::Pair {
                return Err("a full house is a triple and a pair".into());
            }
            Ok(Combo { kind: Kind::FullHouse, rank: t.rank, len: 0, aux: p.rank, cards: t.cards | p.cards })
        }
        "PairStep" => {
            let pairs =
                list(field(v, "pairs")?)?.iter().map(combo_from_json).collect::<Result<Vec<_>>>()?;
            let rank = pairs.iter().map(|p| p.rank).min().ok_or("an empty pair step")?;
            if pairs.len() > 13 {
                return Err("a pair step has at most 13 pairs".into());
            }
            let cards = pairs.iter().fold(0, |m, p| m | p.cards);
            Ok(Combo { kind: Kind::PairStep, rank, len: pairs.len() as u8, aux: 0, cards })
        }
        "Straight" => match v.get("phoenix_as_rank") {
            None | Some(Value::Null) => run(Kind::Straight, 0),
            Some(r) => run(Kind::Straight, in_range(r, "phoenix_as_rank", 14)?),
        },
        "StraightFlushBomb" => run(Kind::StraightFlush, 0),
        other => Err(format!("unknown combination kind: {other:?}")),
    }
}

/// Cards of one rank by suit, the Phoenix last.
fn set_json(kind: &str, cards: Cards) -> Value {
    json!({"kind": kind, "cards": iter(cards).collect::<Vec<_>>()})
}

pub fn combo_to_json(c: &Combo) -> Value {
    let phoenix = c.cards & 1 << PHOENIX;
    let at = |rank: u8| of_rank(c.cards, rank);
    let filled = |rank: u8, n: u32| at(rank) | if at(rank).count_ones() < n { phoenix } else { 0 };
    // A straight in rank order, the Phoenix at the rank it stands for.
    let run = || -> Vec<u8> {
        let card = |r: u8| match r {
            r if r == c.aux => PHOENIX,
            1 => MAHJONG,
            r => at(r).trailing_zeros() as u8,
        };
        (c.rank..c.rank + c.len).map(card).collect()
    };
    match c.kind {
        Kind::Single => {
            let as_rank = (c.aux == 1).then(|| c.rank as f64 / 2.0);
            json!({"kind": "Single", "card": c.cards.trailing_zeros(), "as_rank": as_rank})
        }
        Kind::Pair => set_json("Pair", c.cards),
        Kind::Triple => set_json("Triple", c.cards),
        Kind::FourBomb => set_json("FourOfAKindBomb", c.cards),
        Kind::FullHouse => json!({
            "kind": "FullHouse",
            "triple": set_json("Triple", filled(c.rank, 3)),
            "pair": set_json("Pair", filled(c.aux, 2)),
        }),
        Kind::PairStep => json!({
            "kind": "PairStep",
            "pairs": (c.rank..c.rank + c.len).map(|r| set_json("Pair", filled(r, 2))).collect::<Vec<_>>(),
        }),
        Kind::Straight => json!({
            "kind": "Straight",
            "cards": run(),
            "phoenix_as_rank": (c.aux != 0).then_some(c.aux),
        }),
        Kind::StraightFlush => json!({"kind": "StraightFlushBomb", "cards": run()}),
    }
}

pub fn action_to_json(a: &Action) -> Value {
    match a {
        Action::Pass => json!({"kind": "Pass"}),
        Action::Play(c) => combo_to_json(c),
        Action::Bomb(seat, c) => {
            json!({"kind": "BombInterrupt", "player": seat, "bomb": combo_to_json(c)})
        }
        Action::Wish(rank) => json!({"kind": "MahjongWish", "rank": (*rank != 0).then_some(rank)}),
        Action::Dragon(to) => json!({"kind": "DragonGive", "target": to}),
        Action::Schupfen([next, partner, previous]) => json!({
            "kind": "SchupfenPass",
            "to_next": next, "to_partner": partner, "to_previous": previous,
        }),
    }
}

/// The move in an `/act` answer: the inverse of `action_to_json`.
pub fn action_from_json(v: &Value) -> Result<Action> {
    let slot = |key: &str| card(field(v, key)?);
    Ok(match field(v, "kind")?.as_str().unwrap_or("") {
        "Pass" => Action::Pass,
        "BombInterrupt" => Action::Bomb(seat(field(v, "player")?)?, combo_from_json(field(v, "bomb")?)?),
        "MahjongWish" => Action::Wish(match v.get("rank") {
            None | Some(Value::Null) => 0,
            Some(r) => in_range(r, "wish", 14)?,
        }),
        "DragonGive" => Action::Dragon(seat(field(v, "target")?)?),
        "SchupfenPass" => Action::Schupfen([slot("to_next")?, slot("to_partner")?, slot("to_previous")?]),
        _ => Action::Play(combo_from_json(v)?),
    })
}

/// The `private_state` a client sends for `v`: the inverse of `observation`. `plays`
/// are the open trick's plays with their seats, oldest first, which the state itself
/// does not keep.
pub fn observation_to_json(v: &View, plays: &[(u8, Combo)]) -> Value {
    let p = v.public;
    let h = &p.history;
    let slots = |s: &[u8; 3]| s.iter().map(|c| (*c != NO_CARD).then_some(*c)).collect::<Vec<_>>();
    let seats = |bits: u8| (0..4u8).filter(|s| bits >> s & 1 == 1).collect::<Vec<_>>();
    let bits = |m: u16| (0..13).map(|i| (m >> i & 1) as i32).collect::<Vec<_>>();
    let pending = match &p.pending {
        Pending::None => Value::Null,
        Pending::Schupfen(sent) => json!({
            "kind": "schupfen",
            "submitted": sent.iter().map(|s| (*s != [NO_CARD; 3]).then(|| slots(s))).collect::<Vec<_>>(),
        }),
        Pending::Dragon { winner, points } => json!({"kind": "dragon_give", "winner": winner, "points": points}),
        Pending::Wish(seat) => json!({"kind": "mahjong_wish", "player": seat}),
    };
    json!({
        "player": v.seat,
        "hand": iter(v.hand).collect::<Vec<_>>(),
        "schupfen_received": slots(&v.received),
        "schupfen_given": slots(&v.given),
        "public": {
            "current_player": p.current,
            "hand_sizes": p.hand_sizes,
            "scores": p.scores_at_round_start(),
            "trick": {
                "leader": p.trick.leader,
                "passes": seats(p.trick.passes),
                "plays": plays.iter().map(|(s, c)| json!({"player": s, "combination": combo_to_json(c)})).collect::<Vec<_>>(),
            },
            "mahjong_wish": (p.wish != 0).then_some(p.wish),
            "pending_decision": pending,
            "out_order": p.out_order.get(),
            "tichu_callers": seats(p.tichu),
            "grand_tichu_callers": seats(p.grand),
            "round_points_by_player": p.round_points,
            "played_cards_by_player": p.played_by.map(|c| iter(c).collect::<Vec<_>>()),
            "declined_top_by_player": vec![vec![0; 6]; 4],
            "lead_summary_by_player": h.lead_summary,
            "pass_stats_by_player": h.pass_stats,
            "rich_history": {
                "declined_ctx": h.declined_ctx.map(|r| r.to_vec()),
                "declined_counts": h.declined_counts,
                "declined_lengths": h.declined_lengths,
                "declined_stake": h.declined_stake,
                "declined_bomb": h.declined_bomb,
                "wish_void": h.wish_void.map(bits),
                "wish_soft": h.wish_soft.map(bits),
                "lead_high_single": h.lead_high_single,
                "card_play_order": h.card_play_order.to_vec(),
                "plays_so_far": h.plays_so_far,
            },
        },
    })
}

/// Fields that decode to zeros when absent, which strict mode refuses.
const FEATURE_KEYS: [&str; 5] = [
    "round_points_by_player", "played_cards_by_player", "declined_top_by_player",
    "lead_summary_by_player", "pass_stats_by_player",
];

fn public(v: &Value, require_v7: bool) -> Result<Public> {
    if require_v7 {
        let missing: Vec<_> =
            FEATURE_KEYS.iter().chain(&["rich_history"]).filter(|k| v.get(**k).is_none()).collect();
        if !missing.is_empty() {
            return Err(format!("wire PublicState is missing {missing:?} (require_v7)"));
        }
    }
    let sizes = row::<4>(field(v, "hand_sizes")?)?;
    if sizes.iter().any(|n| !(0..=14).contains(n)) {
        return Err("a hand has 0 to 14 cards".into());
    }
    let pending = match v.get("pending_decision") {
        None | Some(Value::Null) => Pending::None,
        Some(p) => match field(p, "kind")?.as_str().unwrap_or("") {
            "schupfen" => {
                let sent = list(field(p, "submitted")?)?
                    .iter()
                    .map(|s| slots((!s.is_null()).then_some(s)))
                    .collect::<Result<Vec<_>>>()?;
                Pending::Schupfen(sent.try_into().map_err(|_| "submitted: expected a slot per seat")?)
            }
            "dragon_give" => Pending::Dragon {
                winner: seat(field(p, "winner")?)?,
                points: int(field(p, "points")?)?,
            },
            "mahjong_wish" => Pending::Wish(seat(field(p, "player")?)?),
            other => return Err(format!("unknown pending kind: {other:?}")),
        },
    };
    // The wire has the game score at the start of the round.
    let round_points = ints::<4>(v, "round_points_by_player")?;
    let mut scores = row::<2>(field(v, "scores")?)?;
    for (s, p) in round_points.iter().enumerate() {
        scores[s % 2] += p;
    }
    let current = seat(field(v, "current_player")?)?;
    let mut p = Public::new(current, sizes.map(|n| n as u8), scores, pending);
    p.round_points = round_points;

    let trick = field(v, "trick")?;
    for play in trick.get("plays").map_or(Ok(&Vec::new()), list)? {
        let c = combo_from_json(field(play, "combination")?)?;
        p.trick.points += points(c.cards);
        p.trick.top = Some(c);
    }
    p.trick.leader = trick.get("leader").filter(|l| !l.is_null()).map(seat).transpose()?;
    p.trick.passes = seats(trick.get("passes"))?;
    p.wish = match v.get("mahjong_wish") {
        None | Some(Value::Null) => 0,
        Some(r) => {
            let r = in_range(r, "wish", 14)?;
            if r == 1 { return Err("no such wish: 1".into()) }
            r
        }
    };
    p.out_order = OutOrder::default();
    for s in v.get("out_order").map_or(Ok(&Vec::new()), list)? {
        p.out_order.push(seat(s)?);
    }
    p.tichu = seats(v.get("tichu_callers"))?;
    p.grand = seats(v.get("grand_tichu_callers"))?;
    if let Some(played) = v.get("played_cards_by_player") {
        let sets = list(played)?.iter().map(cards).collect::<Result<Vec<_>>>()?;
        p.played_by = sets.try_into().map_err(|_| "played cards: expected a list per seat")?;
    }
    let h = &mut p.history;
    h.lead_summary = rows(v, "lead_summary_by_player")?;
    h.pass_stats = rows(v, "pass_stats_by_player")?;
    if let Some(r) = v.get("rich_history").filter(|r| !r.is_null()) {
        for key in ["declined_ctx", "declined_counts", "declined_lengths", "declined_stake",
                    "declined_bomb", "wish_void", "wish_soft", "lead_high_single",
                    "card_play_order", "plays_so_far"] {
            field(r, key)?;
        }
        h.declined_ctx = rows(r, "declined_ctx")?;
        h.declined_counts = rows(r, "declined_counts")?;
        h.declined_lengths = rows(r, "declined_lengths")?;
        h.declined_stake = ints(r, "declined_stake")?;
        h.declined_bomb = ints(r, "declined_bomb")?;
        let bits = |row: [i32; 13]| {
            row.iter().enumerate().fold(0u16, |m, (i, x)| m | ((*x != 0) as u16) << i)
        };
        h.wish_void = rows(r, "wish_void")?.map(bits);
        h.wish_soft = rows(r, "wish_soft")?.map(bits);
        h.lead_high_single = ints(r, "lead_high_single")?;
        h.card_play_order = ints(r, "card_play_order")?;
        h.plays_so_far = int(field(r, "plays_so_far")?)?;
    }
    Ok(p)
}

pub fn observation(v: &Value, require_v7: bool, require_v8: bool) -> Result<Observation> {
    if require_v8 {
        for key in ["schupfen_received", "schupfen_given"] {
            field(v, key).map_err(|e| format!("wire PrivateState: {e} (require_v8)"))?;
        }
    }
    let o = Observation {
        seat: seat(field(v, "player")?)?,
        hand: cards(field(v, "hand")?)?,
        public: public(field(v, "public")?, require_v7)?,
        received: slots(v.get("schupfen_received"))?,
        given: slots(v.get("schupfen_given"))?,
    };
    if require_v8 && o.received != [NO_CARD; 3] && o.given.contains(&NO_CARD) {
        return Err("wire PrivateState has schupfen_received but no complete 'schupfen_given' \
                    (require_v8)".into());
    }
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> Value {
        json!({
            "player": 0, "hand": [5],
            "schupfen_received": [1, 2, 3], "schupfen_given": [4, 6, 7],
            "public": {
                "current_player": 0, "hand_sizes": [1, 14, 14, 14], "scores": [0, 0], "trick": {},
                "round_points_by_player": [0, 0, 0, 0],
                "played_cards_by_player": [[], [], [], []],
                "declined_top_by_player": vec![[0; 6]; 4],
                "lead_summary_by_player": vec![[0; 2]; 4],
                "pass_stats_by_player": vec![[0; 2]; 4],
                "rich_history": null,
            },
        })
    }

    #[test]
    fn strict_input_refuses_each_missing_field() {
        observation(&state(), true, true).unwrap();
        for key in ["schupfen_received", "schupfen_given"] {
            let mut s = state();
            s.as_object_mut().unwrap().remove(key);
            assert!(observation(&s, true, true).is_err(), "{key}");
            observation(&s, false, false).unwrap();
        }
        for key in FEATURE_KEYS.iter().chain(&["rich_history"]) {
            let mut s = state();
            s["public"].as_object_mut().unwrap().remove(*key);
            assert!(observation(&s, true, true).is_err(), "{key}");
            observation(&s, false, false).unwrap();
        }
    }

    #[test]
    fn strict_input_accepts_empty_slots_before_the_exchange() {
        let mut s = state();
        s["schupfen_received"] = json!([null, null, null]);
        s["schupfen_given"] = json!([null, null, null]);
        observation(&s, true, true).unwrap();
        s["schupfen_received"] = json!([1, 2, 3]);
        assert!(observation(&s, true, true).is_err());
    }
}
