//! A bot behind the web API against Master in this process: full rounds, every deal
//! played twice with the teams swapped, on the decks of `match` (same --seed).
//!
//!     http_match --weights FILE --url http://host:8000 --deals 1000 [--threads 8] [--seed 0]
//!                [--difficulty grandmaster] [--token T] [--fault NAME] [--out FILE] [--start 0]
//!                [--log FILE]
//!
//! Team A asks `/act` and `/call` for every Decision, as an outside client would:
//! Grand Tichu on the first 8 cards, Schupfen, plays, wishes, Dragon gifts, every Bomb
//! Window poll and the Tichu Call at a seat's first play. Team B is Master, answered
//! here from --weights. Without --url the requests are decoded and answered in this
//! process (Master): every deal must then score exactly 0, which checks the encoder.
//!
//! --log appends every request with its answer, a line each, as `log_check` reads them.
//!
//! --fault sends what a client with one mistake would send:
//!   no-windows      team A is never polled in a Bomb Window
//!   no-out-order    `out_order` always empty
//!   starter-leader  `trick.leader` is the seat that opened the trick
//!   round-scores    `scores` includes the points of the round in progress
//!   given-order     `schupfen_given` as [to_previous, to_partner, to_next]
//!   null-history    `rich_history` null
//!   no-history      `rich_history` null, lead and pass counts zero
//!   no-played       `played_cards_by_player` empty
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tichu_core::belief::Logged;
use tichu_core::bot::Nets;
use tichu_core::cards::{points, Cards, Combo, NO_CARD};
use tichu_core::engine::{Action, Game, Pending, Public, View};
use tichu_core::net::Weights;
use tichu_core::search::Rng;
use tichu_core::wire::{action_from_json, observation, observation_to_json};

const MASTER: usize = 9;

/// One keep-alive connection.
struct Client {
    addr: String,
    token: Option<String>,
    conn: Option<BufReader<TcpStream>>,
}

impl Client {
    fn exchange(&mut self, path: &str, body: &str) -> std::io::Result<(u16, String)> {
        if self.conn.is_none() {
            let stream = TcpStream::connect(&self.addr)?;
            stream.set_nodelay(true)?;
            stream.set_read_timeout(Some(Duration::from_secs(120)))?;
            self.conn = Some(BufReader::new(stream));
        }
        let conn = self.conn.as_mut().unwrap();
        let auth = self.token.as_ref().map_or(String::new(), |t| format!("Authorization: Bearer {t}\r\n"));
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n{auth}Content-Length: {}\r\n\r\n",
            self.addr, body.len()
        );
        conn.get_mut().write_all(head.as_bytes())?;
        conn.get_mut().write_all(body.as_bytes())?;
        let bad = |why: &str| std::io::Error::other(why.to_string());
        let mut line = String::new();
        conn.read_line(&mut line)?;
        let status = line.split(' ').nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| bad("no status line"))?;
        let mut length = None;
        loop {
            line.clear();
            conn.read_line(&mut line)?;
            if line.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse::<usize>().ok();
                }
            }
        }
        let mut body = vec![0; length.ok_or_else(|| bad("no content-length"))?];
        conn.read_exact(&mut body)?;
        Ok((status, String::from_utf8_lossy(&body).into_owned()))
    }

    fn post(&mut self, path: &str, body: &Value) -> Value {
        let text = body.to_string();
        for attempt in 0..3 {
            match self.exchange(path, &text) {
                Ok((200, answer)) => return serde_json::from_str(&answer).expect("a JSON answer"),
                Ok((status, answer)) => panic!("{path} answered {status}: {answer}\nrequest: {text}"),
                Err(e) if attempt == 2 => panic!("{path}: {e}"),
                Err(_) => self.conn = None,
            }
        }
        unreachable!()
    }
}

/// Who answers team A.
struct Asker<'a> {
    nets: &'a Nets,
    client: Option<Client>,
    difficulty: &'a str,
    fault: &'a str,
    log: Option<&'a Mutex<std::fs::File>>,
}

#[derive(Default)]
struct Tally {
    deals: Vec<f64>,
    /// `search` of the `/act` answers: kept, changed, timeout, error, none.
    outcomes: BTreeMap<String, usize>,
    /// Time of the answers that were searched.
    search_ms: Vec<f64>,
    calls: usize,
    polls_skipped: usize,
}

impl Asker<'_> {
    fn state(&self, v: &View, plays: &[(u8, Combo)]) -> Value {
        let mut s = observation_to_json(v, plays);
        let p = v.public;
        match self.fault {
            "no-out-order" => s["public"]["out_order"] = json!([]),
            "starter-leader" => {
                if let Some((starter, _)) = plays.first() {
                    s["public"]["trick"]["leader"] = json!(starter);
                }
            }
            "round-scores" => s["public"]["scores"] = json!(p.scores),
            "given-order" => {
                if v.given != [NO_CARD; 3] {
                    s["schupfen_given"] = json!([v.given[2], v.given[1], v.given[0]]);
                }
            }
            "null-history" => s["public"]["rich_history"] = Value::Null,
            "no-history" => {
                s["public"]["rich_history"] = Value::Null;
                s["public"]["lead_summary_by_player"] = json!(vec![[0, 0]; 4]);
                s["public"]["pass_stats_by_player"] = json!(vec![[0, 0]; 4]);
            }
            "no-played" => s["public"]["played_cards_by_player"] = json!([[], [], [], []]),
            _ => {}
        }
        s
    }

    /// Without a service the log has the states alone.
    fn note(&self, path: &str, state: &Value) {
        if let Some(log) = self.log {
            let line = json!({"path": path, "request": {"private_state": state}});
            log.lock().unwrap().write_all(format!("{line}\n").as_bytes()).unwrap();
        }
    }

    fn act(&mut self, v: &View, plays: &[(u8, Combo)], t: &mut Tally) -> Action {
        let state = self.state(v, plays);
        let Some(client) = &mut self.client else {
            self.note("/act", &state);
            let o = observation(&state, true, true).expect("our own state");
            *t.outcomes.entry("none".into()).or_default() += 1;
            return self.nets.act(&o.view(), MASTER, None).expect("a legal move");
        };
        let start = Instant::now();
        let body = json!({"difficulty": self.difficulty, "private_state": state});
        let answer = client.post("/act", &body);
        if let Some(log) = self.log {
            let line = json!({"path": "/act", "request": body, "answer": answer});
            log.lock().unwrap().write_all(format!("{line}\n").as_bytes()).unwrap();
        }
        let outcome = answer["search"].as_str().unwrap_or("none").to_string();
        if outcome != "none" {
            t.search_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
        *t.outcomes.entry(outcome).or_default() += 1;
        assert!(answer["fallback_used"] != json!(true), "the rule bot answered: {answer}");
        action_from_json(&answer["action"]).unwrap_or_else(|e| panic!("{e}: {answer}"))
    }

    fn calls(&mut self, kind: &str, v: &View, plays: &[(u8, Combo)], t: &mut Tally) -> bool {
        let state = self.state(v, plays);
        t.calls += 1;
        let Some(client) = &mut self.client else {
            self.note("/call", &state);
            let o = observation(&state, true, true).expect("our own state");
            return match kind {
                "grand" => self.nets.calls_grand(&o.view(), MASTER),
                _ => self.nets.calls_tichu(&o.view(), MASTER),
            };
        };
        let body = json!({"difficulty": self.difficulty, "kind": kind, "private_state": state});
        let answer = client.post("/call", &body);
        if let Some(log) = self.log {
            let line = json!({"path": "/call", "request": body, "answer": answer});
            log.lock().unwrap().write_all(format!("{line}\n").as_bytes()).unwrap();
        }
        answer["call"].as_bool().expect("a call answer")
    }
}

/// Points of team 0 minus team 1; team A sits at team `first`.
fn play_round(nets: &Nets, a: &mut Asker, first: usize, deck: &[u8], t: &mut Tally) -> f64 {
    let set = |cards: &[u8]| cards.iter().fold(0, |m: Cards, c| m | 1 << c);
    let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
    let is_a = |seat: u8| (seat as usize + first) % 2 == 0;
    let mut grand = 0;
    for s in 0..4u8 {
        let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
        public.grand = grand;
        let hands = dealt.map(|d| set(&d[..8]));
        let state = Game { hands, public, received: [[NO_CARD; 3]; 4] };
        let call = match is_a(s) {
            true => a.calls("grand", &state.view(s), &[], t),
            false => nets.calls_grand(&state.view(s), MASTER),
        };
        grand |= (call as u8) << s;
    }
    let mut table = Logged::new(Game::at_schupfen(dealt.map(set), [0, 0], grand));
    let mut plays: Vec<(u8, Combo)> = Vec::new();
    loop {
        let (actor, in_window) = table.round.next_actor();
        let v = table.round.game.view(actor);
        let action = if !is_a(actor) {
            nets.act(&v, MASTER, None).expect("a legal move")
        } else if in_window && a.fault == "no-windows" {
            t.polls_skipped += 1;
            Action::Pass
        } else {
            a.act(&v, &plays, t)
        };
        let before = plays.clone();
        let done = table.play(action, |v| match is_a(v.seat) {
            true => a.calls("tichu", v, &before, t),
            false => nets.calls_tichu(v, MASTER),
        });
        match action {
            Action::Play(c) => plays.push((actor, c)),
            Action::Bomb(seat, c) => plays.push((seat, c)),
            _ => {}
        }
        let trick = &table.round.game.public.trick;
        if trick.top.is_none() {
            plays.clear();
        } else if !done && table.round.game.public.pending == Pending::None {
            let sum: i32 = plays.iter().map(|(_, c)| points(c.cards)).sum();
            assert_eq!(sum, trick.points, "the trick's plays are not the trick");
        }
        if done {
            let s = table.round.game.public.scores;
            return (s[0] - s[1]) as f64;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: usize| get(name).map_or(default, |s| s.parse().expect("a number"));
    let nets = Nets::load(&Weights::load(get("--weights").expect("--weights").as_ref()).unwrap()).unwrap();
    let addr = get("--url").map(|u| u.trim_start_matches("http://").trim_end_matches('/').to_string());
    let difficulty = get("--difficulty").unwrap_or("grandmaster".into());
    let fault = get("--fault").unwrap_or_default();
    let token = get("--token").or_else(|| std::env::var("TICHU_API_TOKEN").ok());
    let file = get("--out").map(|p| Mutex::new(std::fs::File::options().create(true).append(true).open(p).unwrap()));
    let log = get("--log").map(|p| Mutex::new(std::fs::File::options().create(true).append(true).open(p).unwrap()));
    let (n, seed) = (num("--deals", 1000), num("--seed", 0) as u64);
    let next = AtomicUsize::new(num("--start", 0));
    let total = Mutex::new(Tally::default());
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..num("--threads", 8) {
            s.spawn(|| {
                let client = addr.clone().map(|addr| Client { addr, token: token.clone(), conn: None });
                let mut asker = Asker { nets: &nets, client, difficulty: &difficulty, fault: &fault, log: log.as_ref() };
                loop {
                    let deal = next.fetch_add(1, Ordering::Relaxed);
                    if deal >= n {
                        break;
                    }
                    let mut rng = Rng((seed << 32) + deal as u64);
                    let mut deck: Vec<u8> = (0..56).collect();
                    rng.shuffle(&mut deck);
                    let mut t = Tally::default();
                    let first = play_round(&nets, &mut asker, 0, &deck, &mut t);
                    let second = play_round(&nets, &mut asker, 1, &deck, &mut t);
                    if let Some(f) = &file {
                        let line = json!({"deal": deal, "a": first, "b": second, "search": t.outcomes,
                                          "secs": t.search_ms.iter().sum::<f64>() / 1e3});
                        f.lock().unwrap().write_all(format!("{line}\n").as_bytes()).unwrap();
                    }
                    let mut all = total.lock().unwrap();
                    all.deals.push((first - second) / 2.0);
                    for (k, v) in t.outcomes {
                        *all.outcomes.entry(k).or_default() += v;
                    }
                    all.search_ms.append(&mut t.search_ms);
                    all.calls += t.calls;
                    all.polls_skipped += t.polls_skipped;
                    if all.deals.len() % 100 == 0 {
                        report(&all, start);
                    }
                }
            });
        }
    });
    report(&total.lock().unwrap(), start);
}

fn report(t: &Tally, start: Instant) {
    let n = t.deals.len() as f64;
    let mean = t.deals.iter().sum::<f64>() / n;
    let var = t.deals.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let half = 1.96 * (var / n).sqrt();
    let nonzero = t.deals.iter().filter(|d| **d != 0.0).count();
    println!(
        "{n} deals: {mean:+.2} points a round [{:+.2}, {:+.2}], {nonzero} deals not 0, {:.0} s",
        mean - half, mean + half, start.elapsed().as_secs_f64()
    );
    println!("  /act answers by search: {:?}; {} /call; {} polls skipped", t.outcomes, t.calls, t.polls_skipped);
    let mut ms = t.search_ms.clone();
    if !ms.is_empty() {
        ms.sort_by(f64::total_cmp);
        let at = |q: f64| ms[((ms.len() as f64 * q) as usize).min(ms.len() - 1)];
        println!(
            "  searched answers: mean {:.0} p50 {:.0} p95 {:.0} p99 {:.0} max {:.0} ms",
            ms.iter().sum::<f64>() / ms.len() as f64, at(0.5), at(0.95), at(0.99), ms[ms.len() - 1]
        );
    }
}
