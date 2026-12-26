//! Check a client's request log against what the bot expects.
//!
//!     log_check FILE.jsonl [--examples 3]
//!
//! Each line is JSON holding a `private_state` somewhere (the body sent to `/act` or
//! `/call`, or an object around it), and optionally the bot's answer with its `search`
//! field. `http_match --log` writes such a file. Every state is decoded as the strict
//! image does and then tested for the mistakes a client can make without being
//! refused; states of one seat in one round are also compared with each other. The
//! output is one line per kind of finding, with its count and the first lines it is on.
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::io::BufRead;
use tichu_core::cards::{points, Cards, NO_CARD};
use tichu_core::engine::Pending;
use tichu_core::search::inconsistent;
use tichu_core::wire::observation;

/// The first object under `v` with this key.
fn find<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    match v {
        Value::Object(m) => m.get(key).or_else(|| m.values().find_map(|x| find(x, key))),
        Value::Array(a) => a.iter().find_map(|x| find(x, key)),
        _ => None,
    }
}

#[derive(Default)]
struct Findings(BTreeMap<String, (usize, Vec<usize>)>);

impl Findings {
    fn add(&mut self, what: impl Into<String>, line: usize) {
        let e = self.0.entry(what.into()).or_default();
        e.0 += 1;
        e.1.push(line);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("a log file");
    let examples = args.iter().position(|a| a == "--examples").map_or(3, |i| args[i + 1].parse().unwrap());
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut f = Findings::default();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut count = |what: &str| *counts.entry(what.to_string()).or_default() += 1;
    // Per seat and round (the seat's cards after the exchange): scores, cards given.
    let mut rounds: HashMap<(u8, Cards), ([i32; 2], [u8; 3])> = HashMap::new();
    for (i, line) in file.lines().enumerate() {
        let n = i + 1;
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            f.add("line is not JSON", n);
            continue;
        };
        let Some(state) = find(&v, "private_state") else {
            f.add("line has no private_state", n);
            continue;
        };
        count("states");
        if let Some(d) = find(&v, "difficulty").and_then(Value::as_str) {
            count(&format!("difficulty {d}"));
        }
        if let Some(kind) = v.get("kind").or_else(|| v.get("request").and_then(|r| r.get("kind"))).and_then(Value::as_str) {
            count(&format!("call asked: {kind}"));
        }
        if let Some(answer) = v.get("answer").or_else(|| v.get("response")) {
            match answer.get("search") {
                Some(Value::String(s)) => count(&format!("answer search={s}")),
                Some(Value::Null) => count("answer search=null"),
                _ => {}
            }
        }
        let o = match observation(state, true, true) {
            Ok(o) => o,
            Err(e) => {
                f.add(format!("refused by the strict image: {e}"), n);
                continue;
            }
        };
        let (p, public) = (&o.public, &state["public"]);
        let played = p.played();
        let seat = o.seat as usize;
        // A Grand Tichu ask: eight cards each, nothing else has happened.
        let grand_ask = p.hand_sizes == [8; 4] && played == 0;
        match p.pending {
            Pending::None if grand_ask => count("Grand Tichu asks (8 cards each)"),
            Pending::None if o.seat != p.current => count("Bomb Window polls"),
            Pending::None => count("on-turn plays"),
            Pending::Schupfen(_) => count("Schupfen asks"),
            Pending::Dragon { .. } => count("Dragon gift asks"),
            Pending::Wish(_) => count("wish asks"),
        }
        if !grand_ask && inconsistent(&o.view()).is_some() {
            f.add("card counts do not add up: hand, played cards and hand_sizes are not 56 cards (search answers \"error\")", n);
        }
        if p.hand_sizes[seat] as u32 != o.hand.count_ones() {
            f.add("hand_sizes of the player is not the length of hand", n);
        }
        if o.hand & played != 0 {
            f.add("a card is both in hand and played", n);
        }
        // The trick.
        let plays = public["trick"].get("plays").and_then(Value::as_array).cloned().unwrap_or_default();
        let last = plays.last().and_then(|x| x.get("player")).and_then(Value::as_u64);
        match (plays.is_empty(), p.trick.leader) {
            (true, Some(_)) => f.add("trick.leader set on an empty trick", n),
            (false, None) => f.add("trick.leader missing on an open trick", n),
            (false, Some(l)) if last.is_some_and(|x| x != l as u64) => {
                f.add("trick.leader is not the seat of the last play (it must be the current winner, not the starter)", n)
            }
            _ => {}
        }
        if let Some(l) = p.trick.leader {
            if p.trick.passes >> l & 1 == 1 {
                f.add("trick.leader is among trick.passes", n);
            }
        }
        // Seats that are out.
        if played != 0 {
            let empty = (0..4u8).filter(|s| p.hand_sizes[*s as usize] == 0).fold(0u8, |m, s| m | 1 << s);
            let out = p.out_order.get().iter().fold(0u8, |m, s| m | 1 << s);
            if empty != out {
                f.add("out_order is not the seats with no cards (Endgame Solver off, net misled)", n);
            }
        }
        // Points banked this round: every played card not in the open trick.
        let open: Cards = if p.trick.top.is_some() || matches!(p.pending, Pending::Dragon { .. }) {
            plays.iter().filter_map(|x| tichu_core::wire::combo_from_json(&x["combination"]).ok()).fold(0, |m, c| m | c.cards)
        } else {
            0
        };
        if !matches!(p.pending, Pending::Dragon { .. })
            && p.round_points.iter().sum::<i32>() != points(played & !open)
        {
            f.add("round_points_by_player is not the points of the finished tricks", n);
        }
        // History.
        let h = &p.history;
        if public["rich_history"].is_null() {
            f.add("rich_history is null (accepted, but the net then sees an empty round)", n);
        } else if played != 0 {
            let ordered = (0..56u8).filter(|c| h.card_play_order[*c as usize] != 0).fold(0, |m: Cards, c| m | 1 << c);
            if ordered != played {
                f.add("card_play_order does not mark exactly the played cards", n);
            } else if h.card_play_order.iter().max() != Some(&h.plays_so_far) {
                f.add("plays_so_far is not the highest index in card_play_order", n);
            }
        }
        if played.count_ones() >= 8 {
            if h.lead_summary.iter().all(|r| r[0] == 0) {
                f.add("lead_summary_by_player is all zero after cards were played", n);
            }
            if h.pass_stats.iter().all(|r| r[1] == 0) {
                f.add("pass_stats_by_player is all zero after cards were played", n);
            }
        }
        // The exchange.
        if o.received != [NO_CARD; 3] {
            if o.given.iter().any(|c| o.hand >> c & 1 == 1) {
                f.add("a card of schupfen_given is in hand", n);
            }
            let elsewhere = (0..3).any(|k| {
                let receiver = (seat + 1 + k) % 4;
                (0..4).any(|s| s != receiver && p.played_by[s] >> o.given[k] & 1 == 1)
            });
            if elsewhere {
                f.add("a card of schupfen_given was played by another seat than its receiver (order is [to_next, to_partner, to_previous])", n);
            }
            if o.received.iter().any(|c| (o.hand | p.played_by[seat]) >> c & 1 == 0) {
                f.add("a card of schupfen_received is neither in hand nor played by the player", n);
            }
            let key = (o.seat, o.hand | p.played_by[seat]);
            let now = (p.scores_at_round_start(), o.given);
            match rounds.get(&key) {
                None => {
                    count("rounds per seat");
                    rounds.insert(key, now);
                }
                Some(first) => {
                    if first.0 != now.0 {
                        f.add("scores changed within a round (it must be the game score at the start of the round)", n);
                    }
                    if first.1 != now.1 {
                        f.add("schupfen_given changed within a round", n);
                    }
                }
            }
        }
        if p.scores_at_round_start().iter().any(|s| s % 5 != 0) {
            f.add("scores is not a multiple of 5", n);
        }
    }
    println!("counts:");
    for (what, n) in &counts {
        println!("  {n:>9}  {what}");
    }
    let polls = counts.get("Bomb Window polls").copied().unwrap_or(0);
    let rounds_seen = counts.get("rounds per seat").copied().unwrap_or(0);
    if rounds_seen >= 50 && polls == 0 {
        println!("  no Bomb Window poll in {rounds_seen} rounds: the bot is never offered an out-of-turn bomb");
    }
    println!("findings:{}", if f.0.is_empty() { " none" } else { "" });
    for (what, (n, lines)) in &f.0 {
        let at: Vec<String> = lines.iter().take(examples).map(|l| l.to_string()).collect();
        println!("  {n:>9}  {what}  (lines {})", at.join(", "));
    }
}
