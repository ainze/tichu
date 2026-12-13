//! Compare the nets with PyTorch's answers on recorded inputs, and time them.
use std::time::Instant;
use tichu_service::{kernels, net::*};

fn floats(p: String) -> Vec<f32> {
    std::fs::read(&p).expect(&p).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn main() {
    let dir = std::env::args().nth(1).expect("dir");
    let w = Weights::load(format!("{dir}/w.safetensors").as_ref()).unwrap();
    println!("{:?} {:?}", kernels::isa(), w.metadata);
    let mut s = Scratch::default();
    let mut out = Vec::new();
    for (name, dim) in [("schupfen", 168), ("tichu", 2), ("grand", 2)] {
        let net = SmallNet::load(&w, name, 965, 9).unwrap();
        let (x, y) = (floats(format!("{dir}/{name}.x")), floats(format!("{dir}/{name}.y")));
        let mut worst = 0f32;
        let t = Instant::now();
        let n = y.len() / dim;
        for i in 0..n {
            net.logits(&SparseInput::from_dense(&x[i * 965..(i + 1) * 965]), &mut out, &mut s);
            for (a, b) in out.iter().zip(&y[i * dim..(i + 1) * dim]) {
                worst = worst.max((a - b).abs());
            }
        }
        println!("{name}: {n} rows, largest difference {worst:.2e}, {:.0} us each", t.elapsed().as_micros() as f64 / n as f64);
    }
    let (x, y) = (floats(format!("{dir}/policy.x")), floats(format!("{dir}/policy.y")));
    let (wide, dim) = (2774, 1825);
    let n = y.len() / dim;
    let inputs: Vec<_> = (0..n).map(|i| SparseInput::from_dense(&x[i * wide..(i + 1) * wide])).collect();
    for compressed in [false, true] {
        let net = Policy::load(&w, 965, 9, compressed).unwrap();
        let (mut worst, mut same, mut rows) = (0f32, 0, 0);
        let mut legal_rows = Vec::new();
        for (i, x) in inputs.iter().enumerate() {
            let legal: Vec<u16> = x.index.iter().filter(|&&j| j >= 965).map(|j| j - 965).collect();
            if legal.is_empty() {
                continue;
            }
            net.logits(x, Head::Play, &legal, &mut out, &mut s);
            let truth: Vec<f32> = legal.iter().map(|&j| y[i * dim + j as usize]).collect();
            for (a, b) in out.iter().zip(&truth) {
                worst = worst.max((a - b).abs());
            }
            let top = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
            same += (top(&out) == top(&truth)) as usize;
            rows += 1;
            legal_rows.push((i, legal));
        }
        println!("policy compressed={compressed}: {rows} rows, same top move {:.2}%, largest difference {worst:.2e}",
                 100.0 * same as f64 / rows as f64);
        let mut off = 0f32;
        for (i, x) in inputs.iter().enumerate() {
            if x.index.iter().any(|&j| j >= 965) {
                continue;
            }
            for (head, at, k) in [(Head::Wish, 1809, 14u16), (Head::Dragon, 1823, 2)] {
                net.logits(x, head, &(0..k).collect::<Vec<_>>(), &mut out, &mut s);
                for (j, a) in out.iter().enumerate() {
                    off = off.max((a - y[i * dim + at + j]).abs());
                }
            }
        }
        print!("  wish/dragon, {} rows: largest difference {off:.2e}; us per row at batch", n - rows);
        for batch in [1, 4, 12, 24, 48] {
            let t = Instant::now();
            let mut done = 0;
            for _ in 0..4 {
                for chunk in legal_rows.chunks_exact(batch) {
                    let xs: Vec<_> = chunk.iter().map(|(i, _)| &inputs[*i]).collect();
                    let wanted: Vec<&[u16]> = chunk.iter().map(|(_, l)| &l[..]).collect();
                    out.clear();
                    net.logits_batch(&xs, Head::Play, &wanted, &mut out, &mut s);
                    done += batch;
                }
            }
            print!(" {batch}: {:.0}", t.elapsed().as_micros() as f64 / done as f64);
        }
        println!();
    }
}
