//! The bot service: the same web API as the Python one (`tichu_inference.app`).
//!
//! Settings come from the environment:
//!   TICHU_WEIGHTS            weights file (default /app/weights.safetensors)
//!   TICHU_MODEL_ID           name of the served net, on /health, /act and /call
//!   TICHU_SEARCH_WORKERS     searches at once (default: one per core)
//!   TICHU_SEARCH_TIME_LIMIT  seconds before Grandmaster plays Master's move (10)
//!   TICHU_SEARCH_WIDE        1 = Grandmaster's wider search (ADR-0054; the image sets it)
//!   TICHU_REQUIRE_V7, _V8    1 = refuse states without the newer fields
//!   TICHU_RANGES             ranges net: Grandmaster searches in its deals (unset: uniform
//!                            deals; the image sets it, ADR-0051)
//!   TICHU_REVIEW_WORKERS     Game Reviews at once (default 1), apart from the searches
//!   TICHU_REVIEW_TIME_LIMIT  seconds a review may take, waiting included (30)
//!   TICHU_API_TOKEN          when set, /act, /call, /review and /metrics need
//!                            `Authorization: Bearer <token>`; /health stays open
//!   PORT                     default 8000
//!   TZ                       time zone of the log lines (the image sets it; unset: the host's)
//!
//! `tichu-service health` prints a running service's /health and fails if it is not
//! healthy: the image holds nothing else that could ask.

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{body::Bytes, Json, Router};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tichu_core::actions::ACTION_SPACE_VERSION;
use tichu_core::bot::Nets;
use tichu_core::endgame::Solver;
use tichu_core::engine::{Action, Game, Pending};
use tichu_core::features::FEATURIZER_VERSION;
use tichu_core::net::Weights;
use tichu_core::ranges::RangesNet;
use tichu_core::review::{is_reviewed, review, review_call, Choice, Refusal};
use tichu_core::search::{grandmaster, inconsistent, is_considered, sample_world, world, Answer, Config, Rng};
use tichu_core::wire::{action_to_json, combo_from_json, observation, Observation};
use tichu_core::cards::Cards;
use tichu_core::{kernels, rule};
use tokio::sync::Semaphore;

/// The time a log line starts with, such as `2026-12-24 10:01:27 CET`.
fn stamp(at: &jiff::ZonedDateTime) -> impl std::fmt::Display {
    at.strftime("%Y-%m-%d %H:%M:%S %Z")
}

/// Prints one log line, with the time in front: Unraid's log window adds none.
macro_rules! log {
    ($($arg:tt)*) => { println!("{} {}", stamp(&jiff::ZonedDateTime::now()), format_args!($($arg)*)) };
}

/// Each Difficulty and the Skill Decile its net plays at (None = the rule bot).
const TIERS: [(&str, Option<usize>); 5] = [
    ("easy", None),
    ("medium", Some(3)),
    ("hard", Some(6)),
    ("master", Some(9)),
    ("grandmaster", Some(9)),
];
const GRAND_TICHU_HAND_SIZE: u32 = 8;
const LATENCY_WINDOW: usize = 200;
const OUTCOMES: [&str; 4] = ["kept", "changed", "timeout", "error"];
/// Endgame Solver: finished, or past its limit (then the Value Search's move stands).
const SOLVES: [&str; 2] = ["solved", "limit"];

struct App {
    nets: Nets,
    search: Config,
    searches: Arc<Semaphore>,
    time_limit: Duration,
    reviews: Arc<Semaphore>,
    review_time_limit: Duration,
    model_id: Option<String>,
    require_v7: bool,
    require_v8: bool,
    ranges: Option<RangesNet>,
    metrics: Mutex<Metrics>,
}

#[derive(Default)]
struct Metrics {
    requests: HashMap<&'static str, u64>,
    fallbacks: HashMap<&'static str, u64>,
    searches: HashMap<&'static str, u64>,
    endgames: HashMap<&'static str, u64>,
    latency: VecDeque<f64>,
    search_latency: VecDeque<f64>,
}

/// Appended to the access-log line.
#[derive(Clone)]
struct Note(String);

#[tokio::main]
async fn main() -> Result<(), String> {
    let var = |name: &str| std::env::var(name).ok().filter(|s| !s.is_empty());
    let number = |name: &str, default: f64| match var(name) {
        Some(s) => s.parse::<f64>().map_err(|_| format!("{name} is not a number: {s}")),
        None => Ok(default),
    };
    let flag = |name: &str| matches!(var(name).as_deref(), Some("1" | "true"));
    let port = number("PORT", 8000.0)? as u16;
    if std::env::args().nth(1).as_deref() == Some("health") {
        println!("{}", ask_health(port).map_err(|e| e.to_string())?);
        return Ok(());
    }
    let path = var("TICHU_WEIGHTS").unwrap_or("/app/weights.safetensors".into());
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = number("TICHU_SEARCH_WORKERS", cores as f64)?.max(1.0) as usize;
    let app = Arc::new(App {
        nets: Nets::load(&Weights::load(path.as_ref())?)?,
        search: if flag("TICHU_SEARCH_WIDE") { Config::wide() } else { Config::default() },
        searches: Arc::new(Semaphore::new(workers)),
        time_limit: Duration::from_secs_f64(number("TICHU_SEARCH_TIME_LIMIT", 10.0)?.max(0.0)),
        reviews: Arc::new(Semaphore::new(number("TICHU_REVIEW_WORKERS", 1.0)?.max(1.0) as usize)),
        review_time_limit: Duration::from_secs_f64(number("TICHU_REVIEW_TIME_LIMIT", 30.0)?.max(0.0)),
        model_id: var("TICHU_MODEL_ID"),
        require_v7: flag("TICHU_REQUIRE_V7"),
        require_v8: flag("TICHU_REQUIRE_V8"),
        ranges: match var("TICHU_RANGES") {
            Some(p) => Some(RangesNet::load(&Weights::load(p.as_ref())?)?),
            None => None,
        },
        metrics: Mutex::default(),
    });
    std::panic::set_hook(Box::new(|p| log!("{}", p.to_string().replace('\n', " "))));
    log!(
        "serving model_id={:?} cpu={:?} searches_at_once={workers}",
        app.model_id, kernels::isa()
    );
    let token: Option<Arc<str>> = var("TICHU_API_TOKEN").map(Into::into);
    if token.is_none() {
        log!("TICHU_API_TOKEN unset: /act, /call, /review and /metrics answer anyone who can reach the port");
    }
    // The token guards the decisions and the counters; /health stays open so the
    // container's own health check and a deploy can ask it without the secret.
    let guarded = Router::new()
        .route("/metrics", get(metrics))
        .route("/act", post(act))
        .route("/call", post(call))
        .route("/review", post(review_decision))
        .layer(middleware::from_fn(move |req: Request, next: Next| {
            let token = token.clone();
            async move { require_token(token.as_deref(), req, next).await }
        }));
    let router = Router::new()
        .route("/health", get(health))
        .merge(guarded)
        .layer(middleware::from_fn(log_time))
        .with_state(app);
    let listener =
        tokio::net::TcpListener::bind(("0.0.0.0", port)).await.map_err(|e| e.to_string())?;
    axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(stop_signal())
        .await
        .map_err(|e| e.to_string())
}

fn ask_health(port: u16) -> std::io::Result<String> {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port))?;
    s.set_read_timeout(Some(Duration::from_secs(2)))?;
    s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut answer = String::new();
    s.read_to_string(&mut answer)?;
    match answer.split_once("\r\n\r\n") {
        Some((head, body)) if head.starts_with("HTTP/1.1 200") => Ok(body.to_string()),
        _ => Err(std::io::Error::other("not healthy")),
    }
}

async fn stop_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("signal handler");
        tokio::select! { _ = term.recv() => {}, _ = tokio::signal::ctrl_c() => {} }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

/// 401 unless the request carries `Authorization: Bearer <token>`. No token set:
/// everyone is let through, as before.
async fn require_token(token: Option<&str>, req: Request, next: Next) -> Response {
    let Some(token) = token else { return next.run(req).await };
    let given = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    match given {
        Some(given) if same_secret(given.as_bytes(), token.as_bytes()) => next.run(req).await,
        _ => (StatusCode::UNAUTHORIZED, "missing or wrong bearer token").into_response(),
    }
}

/// Compares two secrets in time that depends only on their lengths, so the
/// answer time does not tell a caller how many leading bytes were right.
fn same_secret(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn log_time(ConnectInfo(from): ConnectInfo<SocketAddr>, req: Request, next: Next) -> Response {
    let start = Instant::now();
    let (method, uri, version) = (req.method().clone(), req.uri().clone(), req.version());
    let mut res = next.run(req).await;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let note = res.extensions().get::<Note>().map_or(String::new(), |n| format!(" {}", n.0));
    log!("{from} - \"{method} {uri} {version:?}\" {} {ms:.1}ms{note}", res.status());
    if let Ok(value) = format!("{ms:.1}").parse() {
        res.headers_mut().insert("x-process-time-ms", value);
    }
    res
}

/// A 400 in the shape the Python service gives.
fn refuse(detail: String) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"detail": detail}))).into_response()
}

impl App {
    fn answers_as(&self, tier: &str) -> Option<String> {
        match tier {
            "easy" => Some("rule".into()),
            "grandmaster" => {
                let worlds = self.search.stages.last()?;
                let ranges = if self.ranges.is_some() { "+ranges" } else { "" };
                self.model_id.as_ref().map(|m| format!("{m}+search{worlds}{ranges}+endgame"))
            }
            _ => self.model_id.clone(),
        }
    }

    /// The Difficulty, its decile and the decoded state of a request.
    fn read(&self, body: &Value) -> Result<(&'static str, Option<usize>, Observation), String> {
        let named = body.get("difficulty").unwrap_or(&Value::Null);
        let (tier, decile) = *TIERS
            .iter()
            .find(|t| named.as_str() == Some(t.0))
            .ok_or_else(|| format!("unknown difficulty: {named}"))?;
        let state = body.get("private_state").filter(|s| !s.is_null());
        let state = state.ok_or("private_state is required")?;
        let o = observation(state, self.require_v7, self.require_v8)
            .map_err(|e| format!("malformed private_state: {e}"))?;
        Ok((tier, decile, o))
    }

    /// The policy's move, every legal move ranked, and whether the net failed and the
    /// rule bot answered instead. None when the state has no legal move.
    fn policy_move(&self, o: &Observation, decile: Option<usize>) -> Option<(Action, Vec<Action>, bool)> {
        let v = o.view();
        let Some(decile) = decile else { return rule::act(&v).map(|a| (a, Vec::new(), false)) };
        let net = catch_unwind(AssertUnwindSafe(|| {
            let mut ranked = Vec::new();
            self.nets.act(&v, decile, Some(&mut ranked)).map(|a| (a, ranked))
        }));
        match net {
            Ok(answer) => answer.map(|(action, ranked)| (action, ranked, false)),
            Err(_) => rule::act(&v).map(|a| (a, Vec::new(), true)),
        }
    }
}

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    let mut tiers = TIERS.map(|t| t.0);
    tiers.sort_unstable();
    let models: Map<String, Value> =
        TIERS.iter().map(|(t, _)| (t.to_string(), app.answers_as(t).into())).collect();
    Json(json!({
        "status": "ok",
        "agents": tiers,
        "featurizer_version": FEATURIZER_VERSION,
        "action_space_version": ACTION_SPACE_VERSION,
        "model_id": app.model_id,
        "agent_models": models,
        "requires_v7": app.require_v7,
        "requires_v8": app.require_v8,
        "ranges": app.ranges.is_some(),
    }))
}

async fn act(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let start = Instant::now();
    let deadline = start + app.time_limit;
    let body: Value = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(e) => return refuse(format!("not JSON: {e}")),
    };
    let (tier, decile, o) = match app.read(&body) {
        Ok(read) => read,
        Err(e) => return refuse(e),
    };
    let o = Arc::new(o);
    let (a, b) = (app.clone(), o.clone());
    let first = tokio::task::spawn_blocking(move || a.policy_move(&b, decile)).await.ok().flatten();
    let Some((mut action, ranked, fallback)) = first else {
        return refuse("malformed private_state: no legal move".into());
    };
    let mut outcome = None;
    if tier == "grandmaster" && !fallback && is_considered(&o.view()) {
        // The same Decision imagines the same deals, so a reported move can be replayed.
        let seed = crc32fast::hash(body["private_state"].to_string().as_bytes()) as u64;
        let found = searched(&app, o, action, ranked, seed, deadline).await;
        if let Ok(Some(Answer { solved: Some(solved), .. })) = &found {
            let name = SOLVES[!solved as usize];
            *app.metrics.lock().unwrap().endgames.entry(name).or_default() += 1;
        }
        outcome = Some(match found {
            Ok(Some(best)) if best.action == action => "kept",
            Ok(Some(best)) => {
                action = best.action;
                "changed"
            }
            Ok(None) => "timeout",
            Err(why) => {
                log!("search failed, serving the policy's move: {why}");
                "error"
            }
        });
    }
    app.metrics.lock().unwrap().record(tier, start.elapsed(), fallback, outcome);
    let mut note = format!("difficulty={tier}");
    if let Some(o) = outcome {
        note += &format!(" search={o}");
    }
    let mut res = Json(json!({
        "action": action_to_json(&action),
        "action_index": null,
        "fallback_used": fallback,
        "search": outcome,
        "model_id": app.answers_as(tier),
    }))
    .into_response();
    res.extensions_mut().insert(Note(note));
    res
}

/// Ok(None) when the time ran out, waiting for a free worker included.
async fn searched(
    app: &Arc<App>, o: Arc<Observation>, policy: Action, ranked: Vec<Action>, seed: u64, deadline: Instant,
) -> Result<Option<Answer>, String> {
    if let Some(why) = inconsistent(&o.view()) {
        return Err(why);
    }
    let wait = app.searches.clone().acquire_owned();
    let Ok(permit) = tokio::time::timeout_at(deadline.into(), wait).await else { return Ok(None) };
    let app = app.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let v = o.view();
        let mut solver = Solver::default();
        let mut answer = |deal: &mut dyn FnMut(&mut Rng) -> Game| {
            grandmaster(&app.nets, &app.search, &v, policy, &ranked, seed, Some(deadline), deal, Some(&mut solver))
        };
        match &app.ranges {
            Some(net) => answer(&mut net.dealer(&v)),
            None => answer(&mut |rng| sample_world(&v, rng)),
        }
    })
    .await
    .map_err(|e| e.to_string())
}

/// The parts of a `/review` request past `private_state`.
/// What the reviewed seat did.
enum Played {
    Move(Action),
    /// A Tichu (`grand` false) or Grand Tichu call, made or not.
    Call { grand: bool, called: bool },
}

struct ReviewAsk {
    played: Played,
    real: Option<[Cards; 4]>,
    deals: usize,
    alternatives: usize,
    seed: Option<u64>,
}

const MAX_REVIEW_DEALS: usize = 512;
const MAX_REVIEW_ALTERNATIVES: usize = 8;

fn review_ask(body: &Value) -> Result<ReviewAsk, String> {
    let played = body.get("played").ok_or("played is required")?;
    let card = |key: &str| {
        played[key].as_u64().filter(|c| *c < 56).map(|c| c as u8).ok_or(format!("malformed played: {key} is a card id"))
    };
    let called = || played["call"].as_bool().ok_or("malformed played: call is true or false");
    let played = match played["kind"].as_str() {
        Some("CallTichu") => Played::Call { grand: false, called: called()? },
        Some("CallGrandTichu") => Played::Call { grand: true, called: called()? },
        Some("SchupfenPass") => {
            Played::Move(Action::Schupfen([card("to_next")?, card("to_partner")?, card("to_previous")?]))
        }
        // The seat is the reviewed one; set once private_state is read.
        Some("BombInterrupt") => Played::Move(Action::Bomb(
            0,
            combo_from_json(&played["bomb"]).map_err(|e| format!("malformed played: {e}"))?,
        )),
        Some("Pass") => Played::Move(Action::Pass),
        Some("MahjongWish") => Played::Move(match &played["rank"] {
            Value::Null => Action::Wish(0),
            r => Action::Wish(
                r.as_u64().filter(|r| (2..=14).contains(r)).ok_or("malformed played: wish rank 2 to 14 or null")? as u8,
            ),
        }),
        Some("DragonGive") => Played::Move(Action::Dragon(
            played["target"].as_u64().filter(|t| *t < 4).ok_or("malformed played: Dragon target 0 to 3")? as u8,
        )),
        _ => Played::Move(Action::Play(combo_from_json(played).map_err(|e| format!("malformed played: {e}"))?)),
    };
    let count = |key: &str, default: usize, max: usize| match body.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .filter(|n| (1..=max as u64).contains(n))
            .map(|n| n as usize)
            .ok_or(format!("{key} is a whole number from 1 to {max}")),
    };
    let real = match body.get("real_hands") {
        None | Some(Value::Null) => None,
        Some(v) => Some(real_hands(v).map_err(|e| format!("malformed real_hands: {e}"))?),
    };
    Ok(ReviewAsk {
        played,
        real,
        deals: count("deals", 64, MAX_REVIEW_DEALS)?,
        alternatives: count("alternatives", 3, MAX_REVIEW_ALTERNATIVES)?,
        seed: body.get("seed").and_then(Value::as_u64),
    })
}

/// Four lists of card ids, by seat as `private_state` numbers them.
fn real_hands(v: &Value) -> Result<[Cards; 4], String> {
    let seats = v.as_array().filter(|s| s.len() == 4).ok_or("four lists of card ids")?;
    let (mut hands, mut dealt) = ([0 as Cards; 4], 0 as Cards);
    for (hand, ids) in hands.iter_mut().zip(seats) {
        for id in ids.as_array().ok_or("four lists of card ids")? {
            let id = id.as_u64().filter(|n| *n < 56).ok_or(format!("not a card id: {id}"))?;
            if dealt >> id & 1 == 1 {
                return Err(format!("card {id} is dealt twice"));
            }
            dealt |= 1 << id;
            *hand |= 1 << id;
        }
    }
    Ok(hands)
}

/// Game Review of one Decision: the played move and the policy's next choices, each
/// played to the end of the round in the same deals, every number returned.
async fn review_decision(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let deadline = Instant::now() + app.review_time_limit;
    let body: Value = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(e) => return refuse(format!("not JSON: {e}")),
    };
    let state = match body.get("private_state").filter(|s| !s.is_null()) {
        Some(state) => state,
        None => return refuse("private_state is required".into()),
    };
    let o = match observation(state, app.require_v7, app.require_v8) {
        Ok(o) => o,
        Err(e) => return refuse(format!("malformed private_state: {e}")),
    };
    let ask = match review_ask(&body) {
        Ok(ask) => ask,
        Err(e) => return refuse(e),
    };
    // A Grand Tichu call is made on eight cards, before the rest is dealt.
    let on_eight = matches!(ask.played, Played::Call { grand: true, .. });
    if let Some(why) = inconsistent(&o.view()).filter(|_| !on_eight) {
        return refuse(format!("inconsistent private_state: {why}"));
    }
    if let Some(hands) = ask.real {
        let v = o.view();
        let sizes = hands.map(|h| h.count_ones() as u8);
        if hands[v.seat as usize] != v.hand || sizes != v.public.hand_sizes {
            return refuse("real_hands do not match the hand and hand sizes of private_state".into());
        }
    }
    let seed = ask.seed.unwrap_or_else(|| crc32fast::hash(state.to_string().as_bytes()) as u64);
    let wait = app.reviews.clone().acquire_owned();
    let Ok(permit) = tokio::time::timeout_at(deadline.into(), wait).await else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"detail": "review timed out"}))).into_response();
    };
    let a = app.clone();
    let (deals, alternatives) = (ask.deals, ask.alternatives);
    let done = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let v = o.view();
        let real = ask.real.map(|hands| world(&v, hands));
        let run = |deal: &mut dyn FnMut(&mut Rng) -> Game| match ask.played {
            Played::Call { grand, called } => review_call(
                &a.nets, &a.search, &v, grand, called, deals, seed, Some(deadline), deal, real.as_ref(),
            ),
            Played::Move(played) => {
                let played = match played {
                    Action::Bomb(_, c) => Action::Bomb(v.seat, c),
                    p => p,
                };
                let mut ranked = Vec::new();
                if let Action::Schupfen(_) = played {
                    ranked = a.nets.schupfen_options(&v, a.search.decile);
                } else if is_reviewed(&v) {
                    a.nets.act(&v, a.search.decile, Some(&mut ranked));
                }
                review(
                    &a.nets, &a.search, &v, played, &ranked, alternatives, deals, seed, Some(deadline), deal,
                    real.as_ref(),
                )
            }
        };
        match &a.ranges {
            _ if on_eight => run(&mut |_| unreachable!("a Grand Tichu review deals its own")),
            // The ranges net reads play; at the Schupfen every unseen card is equally likely.
            _ if matches!(v.public.pending, Pending::Schupfen(_)) => run(&mut |rng| sample_world(&v, rng)),
            Some(net) => run(&mut net.dealer(&v)),
            None => run(&mut |rng| sample_world(&v, rng)),
        }
    })
    .await;
    let r = match done {
        Ok(Ok(r)) => r,
        Ok(Err(Refusal::NotReviewed)) => {
            return refuse("not a reviewed decision here (calls, Bomb Window polls with no bomb, ...)".into());
        }
        Ok(Err(Refusal::NotLegal)) => return refuse("played is not a legal move here".into()),
        Ok(Err(Refusal::Timeout)) => {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"detail": "review timed out"}))).into_response();
        }
        Err(e) => {
            log!("review failed: {e}");
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": "review failed"}))).into_response();
        }
    };
    let finite = |x: f64| if x.is_finite() { json!(x) } else { json!(if x > 0.0 { "inf" } else { "-inf" }) };
    let candidates: Vec<Value> = r
        .candidates
        .iter()
        .map(|c| {
            json!({
                "action": choice_to_json(&c.choice),
                "policy_rank": c.policy_rank,
                "mean": c.mean,
                "lead": c.lead,
                "t": finite(c.t),
                "wins": c.wins,
                "real": c.real,
            })
        })
        .collect();
    let ranges = if app.ranges.is_some() { "+ranges" } else { "" };
    let mut res = Json(json!({
        "model_id": app.model_id.as_ref().map(|m| match r.exact {
            true => format!("{m}+review+endgame"),
            false => format!("{m}+review{}{ranges}", r.deals),
        }),
        "deals": r.deals,
        "exact": r.exact,
        "seed": seed,
        "played": r.played,
        "best": r.best,
        "points_lost": r.points_lost(),
        "candidates": candidates,
        "likely": likely(&r.holds),
    }))
    .into_response();
    let note = format!("review lost={:.1} deals={}", r.points_lost(), r.deals);
    res.extensions_mut().insert(Note(note));
    res
}

fn choice_to_json(c: &Choice) -> Value {
    match c {
        Choice::Move(a) => action_to_json(a),
        Choice::Tichu(call) => json!({"kind": "CallTichu", "call": call}),
        Choice::Grand(call) => json!({"kind": "CallGrandTichu", "call": call}),
    }
}

/// Per seat (as `private_state` numbers them), the cards held in at least 5% of the
/// imagined deals and that share, to two places; empty for the reviewed seat.
fn likely(holds: &[[f32; 56]; 4]) -> Value {
    let seats: Vec<Value> = holds
        .iter()
        .map(|seat| {
            let cards: Vec<Value> = (0..56)
                .filter(|c| seat[*c] >= 0.05)
                .map(|c| json!([c, (seat[c] * 100.0).round() / 100.0]))
                .collect();
            json!(cards)
        })
        .collect();
    json!(seats)
}

async fn call(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let body: Value = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(e) => return refuse(format!("not JSON: {e}")),
    };
    let (tier, decile, o) = match app.read(&body) {
        Ok(read) => read,
        Err(e) => return refuse(e),
    };
    let grand = match body["kind"].as_str() {
        Some("grand") => true,
        Some("tichu") => false,
        _ => {
            let kind = &body["kind"];
            return refuse(format!("unknown call kind: {kind} (expected 'tichu' or 'grand')"));
        }
    };
    let held = o.hand.count_ones();
    if grand && held != GRAND_TICHU_HAND_SIZE {
        return refuse(format!(
            "grand-tichu call requires an {GRAND_TICHU_HAND_SIZE}-card hand, got {held}"
        ));
    }
    let a = app.clone();
    let called = tokio::task::spawn_blocking(move || match decile {
        Some(d) if grand => a.nets.calls_grand(&o.view(), d),
        Some(d) => a.nets.calls_tichu(&o.view(), d),
        None => false,
    });
    let called = called.await.unwrap_or(false); // a failed net declines
    let mut res = Json(json!({"call": called, "model_id": app.answers_as(tier)})).into_response();
    let kind = if grand { "grand" } else { "tichu" };
    res.extensions_mut().insert(Note(format!("difficulty={tier} call:{kind}={called}")));
    res
}

impl Metrics {
    fn record(&mut self, tier: &'static str, took: Duration, fallback: bool, outcome: Option<&'static str>) {
        *self.requests.entry(tier).or_default() += 1;
        *self.fallbacks.entry(tier).or_default() += fallback as u64;
        let window = match outcome {
            Some(o) => {
                *self.searches.entry(o).or_default() += 1;
                &mut self.search_latency
            }
            None => &mut self.latency,
        };
        if window.len() == LATENCY_WINDOW {
            window.pop_front();
        }
        window.push_back(took.as_secs_f64() * 1000.0);
    }
}

async fn metrics(State(app): State<Arc<App>>) -> Response {
    let m = app.metrics.lock().unwrap();
    let mut out = String::new();
    let mut counter = |name: &str, help: &str, label: &str, keys: &[&'static str], counts: &HashMap<&str, u64>| {
        out += &format!("# HELP tichu_{name}_total {help}\n# TYPE tichu_{name}_total counter\n");
        for k in keys {
            let n = counts.get(k).unwrap_or(&0);
            out += &format!("tichu_{name}_total{{{label}=\"{k}\"}} {n}\n");
        }
    };
    let tiers = TIERS.map(|t| t.0);
    counter("requests", "Inference requests per difficulty.", "difficulty", &tiers, &m.requests);
    counter("fallback", "Answers by the rule bot after a net failed.", "difficulty", &tiers, &m.fallbacks);
    counter("search", "Searched Decisions per outcome.", "outcome", &OUTCOMES, &m.searches);
    counter("endgame", "Decisions given to the Endgame Solver.", "outcome", &SOLVES, &m.endgames);
    for (name, what, window) in [
        ("latency", "inference", &m.latency),
        ("search_latency", "search", &m.search_latency),
    ] {
        let mut sorted: Vec<f64> = window.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        for (label, q) in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)] {
            let name = format!("tichu_{name}_{label}_ms");
            let at = (sorted.len() as f64 * q) as usize;
            let value = sorted.get(at).copied().unwrap_or(0.0);
            out += &format!("# HELP {name} Rolling-window {what} latency.\n# TYPE {name} gauge\n{name} {value:.3}\n");
        }
    }
    ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], out).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    fn guarded(token: Option<&str>) -> Router {
        let token: Option<Arc<str>> = token.map(Into::into);
        Router::new()
            .route("/act", post(|| async { "ok" }))
            .layer(middleware::from_fn(move |req: Request, next: Next| {
                let token = token.clone();
                async move { require_token(token.as_deref(), req, next).await }
            }))
    }

    async fn status(router: Router, auth: Option<&str>) -> StatusCode {
        let mut req = Request::builder().method("POST").uri("/act");
        if let Some(a) = auth {
            req = req.header(header::AUTHORIZATION, a);
        }
        router.oneshot(req.body(Body::empty()).unwrap()).await.unwrap().status()
    }

    #[tokio::test]
    async fn token_is_required_when_set() {
        assert_eq!(status(guarded(Some("s3cret")), None).await, StatusCode::UNAUTHORIZED);
        assert_eq!(status(guarded(Some("s3cret")), Some("Bearer wrong!")).await, StatusCode::UNAUTHORIZED);
        assert_eq!(status(guarded(Some("s3cret")), Some("Bearer s3cre")).await, StatusCode::UNAUTHORIZED);
        assert_eq!(status(guarded(Some("s3cret")), Some("s3cret")).await, StatusCode::UNAUTHORIZED);
        assert_eq!(status(guarded(Some("s3cret")), Some("Bearer s3cret")).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn no_token_lets_everyone_through() {
        assert_eq!(status(guarded(None), None).await, StatusCode::OK);
        assert_eq!(status(guarded(None), Some("Bearer anything")).await, StatusCode::OK);
    }

    #[test]
    fn log_lines_start_with_local_time() {
        let at = |t: &str, zone| t.parse::<jiff::Timestamp>().unwrap().in_tz(zone).unwrap();
        let line = |z| stamp(&z).to_string();
        assert_eq!(line(at("2026-12-24T09:01:27Z", "Europe/Brussels")), "2026-12-24 10:01:27 CET");
        assert_eq!(line(at("2026-07-24T09:01:27Z", "Europe/Brussels")), "2026-07-24 11:01:27 CEST");
    }

    #[test]
    fn same_secret_compares_whole_secrets() {
        assert!(same_secret(b"abc", b"abc"));
        assert!(!same_secret(b"abc", b"abd"));
        assert!(!same_secret(b"abc", b"abcd"));
        assert!(!same_secret(b"", b"a"));
    }
}
