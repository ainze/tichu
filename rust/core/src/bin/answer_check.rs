//! Compare Rust's answers with those recorded by the retired `parity/answers.py`
//! (tag `pre-phase-6`, ADR-0050 phase 6).
use serde_json::Value;
use std::collections::BTreeMap;
use tichu_core::bot::Nets;
use tichu_core::engine::{Action, Pending};
use tichu_core::net::Weights;
use tichu_core::search::{is_searched, play_out, world, Config};
use tichu_core::wire::{action_to_json, observation};

/// Python lists the cards of a set in no fixed order.
fn sorted(v: &Value) -> Value {
    match v {
        Value::Object(o) => o.iter().map(|(k, v)| (k.clone(), sorted(v))).collect(),
        Value::Array(a) => {
            let mut a: Vec<Value> = a.iter().map(sorted).collect();
            if a.iter().all(Value::is_number) {
                a.sort_by_key(Value::as_u64);
            }
            a.into()
        }
        v => v.clone(),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let w = Weights::load(args.next().expect("weights file").as_ref()).unwrap();
    let nets = Nets::load(&w).unwrap();
    let cfg = Config { compressed: false, ..Config::default() };
    let mut same: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let mut shown = 0;
    for path in args {
        for line in std::fs::read_to_string(&path).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            let o = observation(&row["state"], true, true).unwrap();
            let v = o.view();
            let mut note = |what: String, rust: Value, python: &Value| {
                let n = same.entry(what.clone()).or_default();
                n[1] += 1;
                if sorted(&rust) == sorted(python) {
                    n[0] += 1;
                } else if shown < 12 {
                    shown += 1;
                    println!("{what}: Rust {rust} Python {python}");
                }
            };
            for decile in [3, 6, 9] {
                let d = decile.to_string();
                if let Some(call) = row.get("call") {
                    let kind = row["kind"].as_str().unwrap();
                    let ours = match kind {
                        "grand" => nets.calls_grand(&v, decile),
                        _ => nets.calls_tichu(&v, decile),
                    };
                    note(format!("{kind} call"), ours.into(), &call[&d]);
                } else {
                    let what = match v.public.pending {
                        Pending::None if v.public.is_bomb_window_seat(v.seat) => "bomb window",
                        Pending::None => "play",
                        Pending::Schupfen(_) => "schupfen",
                        Pending::Dragon { .. } => "dragon",
                        Pending::Wish(_) => "wish",
                    };
                    let ours = nets.act(&v, decile, None).unwrap();
                    note(what.into(), action_to_json(&ours), &row["act"][&d]);
                }
            }
            let Some(s) = row.get("search") else { continue };
            assert!(is_searched(&v));
            let mut ranked: Vec<Action> = Vec::new();
            nets.act(&v, 9, Some(&mut ranked));
            ranked.truncate(3);
            let moves: Vec<Value> = ranked.iter().map(action_to_json).collect();
            note("candidates".into(), moves.clone().into(), &s["moves"]);
            if sorted(&Value::from(moves)) != sorted(&s["moves"]) {
                continue;
            }
            let worlds: Vec<_> = s["worlds"].as_array().unwrap().iter().map(|w| {
                let hand = |h: &Value| {
                    h.as_array().unwrap().iter().fold(0u64, |m, c| m | 1 << c.as_u64().unwrap())
                };
                world(&v, [0, 1, 2, 3].map(|i| hand(&w[i])))
            }).collect();
            let values = play_out(&nets, &cfg, v.seat, &ranked, &worlds, None).unwrap();
            for (ours, theirs) in values.iter().zip(s["values"].as_array().unwrap()) {
                for (a, b) in ours.iter().zip(theirs.as_array().unwrap()) {
                    note("play-out result".into(), (*a).into(), b);
                }
            }
        }
    }
    for (what, [same, all]) in same {
        println!("{what:16} {same} of {all} the same");
    }
}
