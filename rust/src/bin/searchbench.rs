//! Time one search per recorded wire state (one per line), on one thread.
//!
//!     searchbench WEIGHTS STATES.jsonl
use std::time::Instant;
use tichu_service::{bot::Nets, net::Weights, search::*, wire::observation};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let nets = Nets::load(&Weights::load(args[1].as_ref()).unwrap()).unwrap();
    let states = std::fs::read_to_string(&args[2]).unwrap();
    let states: Vec<_> = states
        .lines()
        .map(|l| observation(&serde_json::from_str(l).unwrap(), false, false).unwrap())
        .filter(|o| is_searched(&o.view()))
        .collect();
    let settings: [(&str, Vec<usize>, bool); 7] = [
        ("16 deals, stops early, int8", vec![4, 8, 16], true),
        ("16 deals, stops early, full net", vec![4, 8, 16], false),
        ("16 deals, all played, int8", vec![16], true),
        ("16 deals, all played, full net", vec![16], false),
        ("32 deals, all played, full net", vec![32], false),
        ("64 deals, stops early, int8", vec![4, 8, 16, 32, 64], true),
        ("128 deals, stops early, int8", vec![4, 8, 16, 32, 64, 128], true),
    ];
    for (name, stages, compressed) in settings {
        let cfg = Config { stages, compressed, ..Config::default() };
        let mut ms: Vec<f64> = states
            .iter()
            .map(|o| {
                let mut ranked = Vec::new();
                nets.act(&o.view(), cfg.decile, Some(&mut ranked));
                let start = Instant::now();
                search(&nets, &cfg, &o.view(), &ranked, 1, None);
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        println!(
            "{name:34} mean {:4.0} p95 {:4.0} max {:4.0} ms ({} moves)",
            ms.iter().sum::<f64>() / ms.len() as f64, ms[ms.len() * 95 / 100], ms[ms.len() - 1], ms.len()
        );
    }
}
