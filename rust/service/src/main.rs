//! The bot service: the same web API as the Python one (`tichu_inference.app`).
//!
//! Settings come from the environment:
//!   TICHU_WEIGHTS            weights file (default /app/weights.safetensors)
//!   TICHU_MODEL_ID           name of the served net, on /health, /act and /call
//!   TICHU_SEARCH_WORKERS     searches at once (default: one per core)
//!   TICHU_SEARCH_TIME_LIMIT  seconds before Grandmaster plays Master's move (10)
//!   TICHU_REQUIRE_V7, _V8    1 = refuse states without the newer fields
//!   TICHU_RANGES             ranges net: Grandmaster searches in its deals (unset: uniform
//!                            deals; the image sets it, ADR-0051)
//!   TICHU_API_TOKEN          when set, /act, /call and /metrics need
//!                            `Authorization: Bearer <token>`; /health stays open
//!   PORT                     default 8000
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
use tichu_core::engine::Action;
use tichu_core::features::FEATURIZER_VERSION;
use tichu_core::net::Weights;
use tichu_core::ranges::RangesNet;
use tichu_core::search::{inconsistent, is_searched, search, search_in, Config};
use tichu_core::wire::{action_to_json, observation, Observation};
use tichu_core::{kernels, rule};
use tokio::sync::Semaphore;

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

struct App {
    nets: Nets,
    search: Config,
    searches: Arc<Semaphore>,
    time_limit: Duration,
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
        search: Config::default(),
        searches: Arc::new(Semaphore::new(workers)),
        time_limit: Duration::from_secs_f64(number("TICHU_SEARCH_TIME_LIMIT", 10.0)?.max(0.0)),
        model_id: var("TICHU_MODEL_ID"),
        require_v7: flag("TICHU_REQUIRE_V7"),
        require_v8: flag("TICHU_REQUIRE_V8"),
        ranges: match var("TICHU_RANGES") {
            Some(p) => Some(RangesNet::load(&Weights::load(p.as_ref())?)?),
            None => None,
        },
        metrics: Mutex::default(),
    });
    println!(
        "serving model_id={:?} cpu={:?} searches_at_once={workers}",
        app.model_id, kernels::isa()
    );
    let token: Option<Arc<str>> = var("TICHU_API_TOKEN").map(Into::into);
    if token.is_none() {
        println!("TICHU_API_TOKEN unset: /act, /call and /metrics answer anyone who can reach the port");
    }
    // The token guards the decisions and the counters; /health stays open so the
    // container's own health check and a deploy can ask it without the secret.
    let guarded = Router::new()
        .route("/metrics", get(metrics))
        .route("/act", post(act))
        .route("/call", post(call))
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
    println!("{from} - \"{method} {uri} {version:?}\" {} {ms:.1}ms{note}", res.status());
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
                self.model_id.as_ref().map(|m| format!("{m}+search{worlds}{ranges}"))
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
    if tier == "grandmaster" && !fallback && is_searched(&o.view()) {
        // The same Decision imagines the same deals, so a reported move can be replayed.
        let seed = crc32fast::hash(body["private_state"].to_string().as_bytes()) as u64;
        let found = searched(&app, o, ranked, seed, deadline).await;
        outcome = Some(match found {
            Ok(Some(best)) if best == action => "kept",
            Ok(Some(best)) => {
                action = best;
                "changed"
            }
            Ok(None) => "timeout",
            Err(why) => {
                eprintln!("search failed, serving the policy's move: {why}");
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
    app: &Arc<App>, o: Arc<Observation>, ranked: Vec<Action>, seed: u64, deadline: Instant,
) -> Result<Option<Action>, String> {
    if let Some(why) = inconsistent(&o.view()) {
        return Err(why);
    }
    let wait = app.searches.clone().acquire_owned();
    let Ok(permit) = tokio::time::timeout_at(deadline.into(), wait).await else { return Ok(None) };
    let app = app.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let v = o.view();
        match &app.ranges {
            Some(net) => search_in(&app.nets, &app.search, &v, &ranked, seed, Some(deadline), &mut net.dealer(&v)),
            None => search(&app.nets, &app.search, &v, &ranked, seed, Some(deadline)),
        }
    })
    .await
    .map_err(|e| e.to_string())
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
    fn same_secret_compares_whole_secrets() {
        assert!(same_secret(b"abc", b"abc"));
        assert!(!same_secret(b"abc", b"abd"));
        assert!(!same_secret(b"abc", b"abcd"));
        assert!(!same_secret(b"", b"a"));
    }
}
