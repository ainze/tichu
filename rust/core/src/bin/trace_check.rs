//! Replay Rounds recorded by the retired `parity/trace.py` (tag `pre-phase-6`) and
//! compare everything derived.
//!
//!     trace_check t.bin [more.bin ...]
use tichu_core::trace::{check, Report};

fn main() {
    let mut report = Report::default();
    for path in std::env::args().skip(1) {
        check(&std::fs::read(&path).unwrap(), &mut report);
    }
    for e in &report.examples {
        println!("{e}");
    }
    println!("{} rounds, {} steps, differences: {:?}", report.rounds, report.steps, report.bad);
    std::process::exit(!report.bad.is_empty() as i32);
}
