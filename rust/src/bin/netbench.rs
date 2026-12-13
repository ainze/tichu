//! Compare the nets with PyTorch's answers on recorded inputs, and time them.
//!
//! The directory holds `weights.safetensors` and, per net, `<net>.x` (dense inputs)
//! and `<net>.y` (PyTorch's outputs at Skill Decile 9) as raw f32.
use std::time::Instant;
use tichu_service::{features::FEATURES, kernels, net::*};

fn floats(p: String) -> Vec<f32> {
    let raw = std::fs::read(&p).expect(&p);
    raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

fn main() {
    let dir = std::env::args().nth(1).expect("directory");
    let w = Weights::load(format!("{dir}/w.safetensors").as_ref()).unwrap();
    println!("{:?} {:?}", kernels::isa(), w.metadata);
    let mut s = Scratch::default();
    let mut out = Vec::new();
    for name in ["schupfen", "tichu", "grand"] {
        let net = SmallNet::load(&w, name).unwrap();
        let (x, y) = (floats(format!("{dir}/{name}.x")), floats(format!("{dir}/{name}.y")));
        let x: Vec<_> = x.chunks_exact(FEATURES).map(SparseInput::from_dense).collect();
        let refs: Vec<_> = x.iter().collect();
        net.logits(&refs, 9, &mut out, &mut s);
        println!("{name}: {} rows, largest difference {:.2e}", x.len(), worst(&out, &y));
    }
    let (x, y) = (floats(format!("{dir}/policy.x")), floats(format!("{dir}/policy.y")));
    let x: Vec<_> = x.chunks_exact(FEATURES + 1809).map(SparseInput::from_dense).collect();
    let y: Vec<_> = y.chunks_exact(1809 + 14 + 2).collect();
    let legal: Vec<Vec<u16>> = x
        .iter()
        .map(|x| x.index.iter().filter(|i| **i >= 965).map(|i| i - 965).collect())
        .collect();
    let plays: Vec<usize> = (0..x.len()).filter(|i| !legal[*i].is_empty()).collect();
    let full = Policy::load(&w, false).unwrap();
    let fast = Policy::compressed(&w, &full).unwrap();
    for (name, net) in [("full", &full), ("compressed", &fast)] {
        let (mut off, mut same, mut other) = (0f32, 0, 0f32);
        let top = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
        for (i, x) in x.iter().enumerate() {
            if legal[i].is_empty() {
                let (wish, dragon): (Vec<u16>, _) = ((0..14).collect(), [0, 1]);
                let rows = [
                    Query { input: x, head: Head::Wish, wanted: &wish },
                    Query { input: x, head: Head::Dragon, wanted: &dragon },
                ];
                net.logits(&rows, 9, &mut out, &mut s);
                other = other.max(worst(&out, &y[i][1809..]));
            } else {
                net.logits(&[Query { input: x, head: Head::Play, wanted: &legal[i] }], 9, &mut out, &mut s);
                let truth: Vec<f32> = legal[i].iter().map(|&j| y[i][j as usize]).collect();
                off = off.max(worst(&out, &truth));
                same += (top(&out) == top(&truth)) as usize;
            }
        }
        println!(
            "{name} policy: {} plays, same top move {:.2}%, largest difference {off:.2e}; {} others, {other:.2e}",
            plays.len(), 100.0 * same as f64 / plays.len() as f64, x.len() - plays.len()
        );
        print!("  us per row at batch");
        for batch in [1, 4, 12, 24, 48] {
            let t = Instant::now();
            let mut done = 0;
            for _ in 0..4 {
                for rows in plays.chunks_exact(batch) {
                    let rows: Vec<_> = rows
                        .iter()
                        .map(|&i| Query { input: &x[i], head: Head::Play, wanted: &legal[i] })
                        .collect();
                    net.logits(&rows, 9, &mut out, &mut s);
                    done += batch;
                }
            }
            print!("  {batch}: {:.0}", t.elapsed().as_micros() as f64 / done as f64);
        }
        println!();
    }
}
