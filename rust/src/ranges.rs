//! The ranges net (`scripts/train_ranges_net.py`): deals the hidden cards slot by slot,
//! each split drawn with the net's chance for it.

use crate::belief::deal_by_slots;
use crate::engine::{Game, View};
use crate::features::{featurize, FEATURES};
use crate::kernels::{gelu, layer_norm, matmul_f32};
use crate::net::{SparseInput, Weights};
use crate::search::Rng;

const SLOTS: usize = 17;

struct Dense {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Dense {
    fn load(w: &Weights, name: &str) -> Result<Self, String> {
        let get = |s: &str| w.tensors.get(&format!("{name}.{s}")).map(|t| t.data.clone())
            .ok_or_else(|| format!("missing {name}.{s}"));
        Ok(Dense { w: get("weight")?, b: get("bias")? })
    }
    fn inputs(&self) -> usize {
        self.w.len() / self.b.len()
    }
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; self.b.len() * (x.len() / self.inputs())];
        matmul_f32(&self.w, &self.b, x, &mut y);
        y
    }
}

/// GELU then layer norm, in place.
fn act_norm(x: &mut Vec<f32>, norm: &Dense) {
    gelu(x);
    let mut y = vec![0.0; x.len()];
    for (a, b) in x.chunks_exact(norm.b.len()).zip(y.chunks_exact_mut(norm.b.len())) {
        layer_norm(a, &norm.w, &norm.b, b);
    }
    *x = y;
}

pub struct RangesNet {
    trunk: [(Dense, Dense); 3],
    head: Dense,
    head_norm: Dense,
    out: Dense,
    /// Whether a slot sees the room left and the splits before it.
    sees_before: bool,
    hidden: usize,
}

impl RangesNet {
    pub fn load(w: &Weights) -> Result<Self, String> {
        let pair = |a: &str, b: &str| -> Result<(Dense, Dense), String> {
            Ok((Dense::load(w, a)?, Dense::load(w, b)?))
        };
        let trunk = [pair("trunk.0", "trunk.2")?, pair("trunk.3", "trunk.5")?, pair("trunk.6", "trunk.8")?];
        let hidden = trunk[2].0.b.len();
        let head = Dense::load(w, "head.0")?;
        let sees_before = head.inputs() == hidden + SLOTS + 3 + SLOTS * 3;
        Ok(RangesNet {
            trunk, head, head_norm: Dense::load(w, "head.2")?, out: Dense::load(w, "head.3")?,
            sees_before, hidden,
        })
    }

    /// Deals for the seat of `v`, one per call.
    pub fn dealer<'a>(&'a self, v: &'a View) -> impl FnMut(&mut Rng) -> Game + 'a {
        let mut chance = self.chances(v);
        move |rng| deal_by_slots(v, rng, &mut chance)
    }

    /// `n` deals for the seat of `v`.
    pub fn deals(&self, v: &View, n: usize, rng: &mut Rng) -> Vec<Game> {
        let mut chance = self.chances(v);
        (0..n).map(|_| deal_by_slots(v, rng, &mut chance)).collect()
    }

    /// Log chance the net gives the true hands, and the deal it makes from them.
    pub fn log_chance(&self, v: &View, truth: &[[u8; 3]], rng: &mut Rng) -> f64 {
        let mut chance = self.chances(v);
        let mut total = 0.0;
        deal_by_slots(v, rng, |slot, options, chosen| {
            let w = chance(slot, options, chosen);
            let j = options.iter().position(|o| *o == truth[slot]).expect("the truth fits");
            total += (w[j] / w.iter().sum::<f64>()).ln();
            options.iter().map(|o| (*o == truth[slot]) as u8 as f64).collect()
        });
        total
    }

    /// The weights of the splits of one slot, as `deal_by_slots` asks for them.
    fn chances<'a>(&'a self, v: &View) -> impl FnMut(usize, &[[u8; 3]], &[[u8; 3]]) -> Vec<f64> + 'a {
        let mut input = SparseInput::default();
        featurize(v, v.seat, &mut input);
        let mut x = vec![0.0; FEATURES];
        input.index.iter().zip(&input.value).for_each(|(i, v)| x[*i as usize] = *v);
        for (dense, norm) in &self.trunk {
            x = dense.run(&x);
            act_norm(&mut x, norm);
        }
        let cols = self.head.inputs();
        let sizes = [1, 2, 3].map(|o| v.public.hand_sizes[((v.seat + o) % 4) as usize] as f32);
        let mut row = vec![0.0; cols];
        row[..self.hidden].copy_from_slice(&x);
        move |slot: usize, options: &[[u8; 3]], chosen: &[[u8; 3]]| {
                    row[self.hidden..].iter_mut().for_each(|r| *r = 0.0);
                    row[self.hidden + slot] = 1.0;
                    if self.sees_before {
                        let at = self.hidden + SLOTS;
                        for k in 0..3 {
                            let used: u8 = chosen.iter().map(|c| c[k]).sum();
                            row[at + k] = (sizes[k] - used as f32) / 14.0;
                        }
                        for (j, c) in chosen.iter().enumerate() {
                            for k in 0..3 {
                                row[at + 3 + j * 3 + k] = c[k] as f32 / 4.0;
                            }
                        }
                    }
                    let mut h = self.head.run(&row);
                    act_norm(&mut h, &self.head_norm);
                    let logits = self.out.run(&h);
                    let top = options.iter().map(|o| logits[index(*o)]).fold(f32::MIN, f32::max);
                    options.iter().map(|o| ((logits[index(*o)] - top) as f64).exp()).collect()
        }
    }
}

/// Index of a split of n cards among the 35 splits of 0 to 4 cards.
pub fn index(x: [u8; 3]) -> usize {
    let n = (x[0] + x[1] + x[2]) as usize;
    [0, 1, 4, 10, 20][n] + (0..x[0] as usize).map(|a| n - a + 1).sum::<usize>() + x[1] as usize
}

