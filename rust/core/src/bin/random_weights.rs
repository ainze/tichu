//! Writes small random nets in the served layout, for running the service without a
//! trained export (local development of the website, Game Review checks). They play
//! legal moves, badly.
//!
//!     cargo run --release --bin random_weights -- random.safetensors [seed]

use tichu_core::net::Weights;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let out = args.next().ok_or("usage: random_weights <out.safetensors> [seed]")?;
    let seed = args.next().map_or(Ok(1), |s| s.parse::<u64>().map_err(|e| e.to_string()))?;
    Weights::random(seed).save(out.as_ref())
}
