//! The four served networks: the policy (play, Wish and Dragon heads), Schupfen,
//! and the two Tichu calls. All share one shape: a sparse first layer, residual
//! blocks (or plain layers), then linear heads.

use crate::kernels::{axpy, gelu, layer_norm, matmul_f32, row_f32, QuantMatrix, MAX_BATCH};
use std::collections::HashMap;

/// One input: the non-zero positions of the features (and the legal mask behind
/// them). Most of the 2,774 inputs are zero, so the first layer only adds columns.
#[derive(Default, Clone)]
pub struct SparseInput {
    pub index: Vec<u16>,
    pub value: Vec<f32>,
}

impl SparseInput {
    pub fn from_dense(x: &[f32]) -> Self {
        let mut s = SparseInput::default();
        for (i, v) in x.iter().enumerate() {
            if *v != 0.0 {
                s.push(i, *v);
            }
        }
        s
    }
    #[inline]
    pub fn push(&mut self, index: usize, value: f32) {
        self.index.push(index as u16);
        self.value.push(value);
    }
}

pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct Weights {
    pub tensors: HashMap<String, Tensor>,
    pub metadata: HashMap<String, String>,
}

impl Weights {
    /// Read a safetensors file of f32 tensors (`rust/export_weights.py`).
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bad = |m: &str| format!("{}: {m}", path.display());
        let size = raw.get(..8).ok_or_else(|| bad("too short"))?;
        let size = u64::from_le_bytes(size.try_into().unwrap()) as usize;
        let head = raw.get(8..8 + size).ok_or_else(|| bad("truncated header"))?;
        let head: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(head).map_err(|e| bad(&e.to_string()))?;
        let body = &raw[8 + size..];
        let mut out = Weights { tensors: HashMap::new(), metadata: HashMap::new() };
        for (name, v) in head {
            if name == "__metadata__" {
                for (k, s) in v.as_object().into_iter().flatten() {
                    out.metadata.insert(k.clone(), s.as_str().unwrap_or("").to_string());
                }
                continue;
            }
            let ints = |key: &str| -> Vec<usize> {
                v[key].as_array().into_iter().flatten().map(|x| x.as_u64().unwrap_or(0) as usize).collect()
            };
            let (shape, span) = (ints("shape"), ints("data_offsets"));
            let bytes = (span.len() == 2).then(|| body.get(span[0]..span[1])).flatten();
            let bytes = bytes.ok_or_else(|| bad("truncated tensor"))?;
            let data: Vec<f32> =
                bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            if v["dtype"] != "F32" || shape.iter().product::<usize>() != data.len() {
                return Err(bad(&format!("unexpected tensor {name}")));
            }
            out.tensors.insert(name, Tensor { shape, data });
        }
        Ok(out)
    }

    fn get(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors.get(name).ok_or_else(|| format!("missing weight {name}"))
    }
    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}

enum Matrix {
    Full(Vec<f32>),
    Compressed(QuantMatrix),
}

pub struct Linear {
    matrix: Matrix,
    bias: Vec<f32>,
    inputs: usize,
}

impl Linear {
    fn load(w: &Weights, name: &str, compressed: bool) -> Result<Self, String> {
        let m = w.get(&format!("{name}.weight"))?;
        let bias = w.get(&format!("{name}.bias"))?.data.clone();
        let inputs = m.shape[1];
        let matrix = if compressed {
            Matrix::Compressed(QuantMatrix::new(&m.data, &bias, inputs))
        } else {
            Matrix::Full(m.data.clone())
        };
        Ok(Linear { matrix, bias, inputs })
    }

    /// One or more inputs, back to back.
    fn run(&self, x: &[f32], y: &mut Vec<f32>, q: &mut Vec<u8>) {
        assert!(x.len() % self.inputs == 0);
        y.resize(self.bias.len() * (x.len() / self.inputs), 0.0);
        match &self.matrix {
            Matrix::Full(w) => matmul_f32(w, &self.bias, x, y),
            Matrix::Compressed(m) => m.matmul(x, y, q),
        }
    }
}

/// The first layer, stored by input column, with the Skill Embedding of the one
/// decile this copy serves already folded into the bias.
struct SparseLayer {
    columns: Vec<f32>,
    bias: Vec<f32>,
    outputs: usize,
}

impl SparseLayer {
    fn load(w: &Weights, name: &str, skill: &str, decile: usize, skill_at: usize) -> Result<Self, String> {
        let m = w.get(&format!("{name}.weight"))?;
        let (outputs, inputs) = (m.shape[0], m.shape[1]);
        let mut columns = vec![0.0; outputs * inputs];
        for r in 0..outputs {
            for c in 0..inputs {
                columns[c * outputs + r] = m.data[r * inputs + c];
            }
        }
        let emb = w.get(skill)?;
        let dim = emb.shape[1];
        let mut bias = w.get(&format!("{name}.bias"))?.data.clone();
        for k in 0..dim {
            let c = skill_at + k;
            axpy(&mut bias, emb.data[decile * dim + k], &columns[c * outputs..(c + 1) * outputs]);
        }
        Ok(SparseLayer { columns, bias, outputs })
    }

    fn run(&self, x: &SparseInput, shift: usize, shift_from: usize, y: &mut Vec<f32>) {
        let start = y.len();
        y.extend_from_slice(&self.bias);
        let y = &mut y[start..];
        for (i, v) in x.index.iter().zip(&x.value) {
            let i = *i as usize;
            let c = if i >= shift_from { i + shift } else { i };
            axpy(y, *v, &self.columns[c * self.outputs..(c + 1) * self.outputs]);
        }
    }
}

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(w: &Weights, name: &str) -> Result<Self, String> {
        Ok(Norm {
            gain: w.get(&format!("{name}.weight"))?.data.clone(),
            bias: w.get(&format!("{name}.bias"))?.data.clone(),
        })
    }
}

impl Norm {
    fn run(&self, x: &[f32], y: &mut [f32]) {
        let n = self.gain.len();
        for (x, y) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
            layer_norm(x, &self.gain, &self.bias, y);
        }
    }
}

struct Block {
    ln1: Norm,
    fc1: Linear,
    ln2: Norm,
    fc2: Linear,
}

/// Buffers one forward reuses; one per thread.
#[derive(Default)]
pub struct Scratch {
    h: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    q: Vec<u8>,
}

/// Sparse first layer, then pre-norm residual blocks, or (Grand Tichu) one GELU layer.
struct Body {
    first: SparseLayer,
    blocks: Vec<Block>,
    plain: Option<Linear>,
    features: usize,
    skill_dim: usize,
}

impl Body {
    fn load(w: &Weights, net: &str, prefix: &str, features: usize, decile: usize, compressed: bool) -> Result<Self, String> {
        let skill = format!("{net}.skill.embedding.weight");
        let skill_dim = w.get(&skill)?.shape[1];
        let residual = w.has(&format!("{prefix}input_proj.weight"));
        let first_name = if residual { format!("{prefix}input_proj") } else { format!("{prefix}net.0") };
        let first = SparseLayer::load(w, &first_name, &skill, decile, features)?;
        let mut blocks = Vec::new();
        while residual && w.has(&format!("{prefix}blocks.{}.fc1.weight", blocks.len())) {
            let b = format!("{prefix}blocks.{}", blocks.len());
            blocks.push(Block {
                ln1: Norm::load(w, &format!("{b}.ln1"))?,
                fc1: Linear::load(w, &format!("{b}.fc1"), compressed)?,
                ln2: Norm::load(w, &format!("{b}.ln2"))?,
                fc2: Linear::load(w, &format!("{b}.fc2"), compressed)?,
            });
        }
        let plain = if residual { None } else { Some(Linear::load(w, &format!("{prefix}net.2"), compressed)?) };
        Ok(Body { first, blocks, plain, features, skill_dim })
    }

    /// Leaves the body's output in `s.h`.
    fn run(&self, xs: &[&SparseInput], s: &mut Scratch) {
        // Columns are features | skill | legal mask; inputs skip the skill slots.
        s.h.clear();
        for x in xs {
            self.first.run(x, self.skill_dim, self.features, &mut s.h);
        }
        for b in &self.blocks {
            s.a.resize(s.h.len(), 0.0);
            b.ln1.run(&s.h, &mut s.a);
            b.fc1.run(&s.a, &mut s.b, &mut s.q);
            gelu(&mut s.b);
            s.a.resize(s.b.len(), 0.0);
            b.ln2.run(&s.b, &mut s.a);
            b.fc2.run(&s.a, &mut s.b, &mut s.q);
            axpy(&mut s.h, 1.0, &s.b);
        }
        if let Some(l) = &self.plain {
            gelu(&mut s.h);
            l.run(&s.h, &mut s.a, &mut s.q);
            gelu(&mut s.a);
            std::mem::swap(&mut s.h, &mut s.a);
        }
    }
}

#[derive(Clone, Copy)]
pub enum Head {
    Play = 0,
    Wish = 1,
    Dragon = 2,
}

struct PolicyHead {
    hidden: Linear,
    out: Vec<f32>,
    out_bias: Vec<f32>,
}

pub struct Policy {
    body: Body,
    project: Linear,
    heads: [PolicyHead; 3],
}

impl Policy {
    pub fn load(w: &Weights, features: usize, decile: usize, compressed: bool) -> Result<Self, String> {
        let head = |name: &str| -> Result<PolicyHead, String> {
            let out = format!("policy.heads.{name}.net.2");
            Ok(PolicyHead {
                hidden: Linear::load(w, &format!("policy.heads.{name}.net.0"), compressed)?,
                out: w.get(&format!("{out}.weight"))?.data.clone(),
                out_bias: w.get(&format!("{out}.bias"))?.data.clone(),
            })
        };
        Ok(Policy {
            body: Body::load(w, "policy", "policy.trunk.", features, decile, compressed)?,
            project: Linear::load(w, "policy.trunk.output_proj", compressed)?,
            heads: [head("play")?, head("wish")?, head("dragon_assignment")?],
        })
    }

    /// Logits of `wanted` outputs of one head (the legal ones are all anyone reads).
    pub fn logits(&self, x: &SparseInput, head: Head, wanted: &[u16], out: &mut Vec<f32>, s: &mut Scratch) {
        out.clear();
        self.logits_batch(&[x], head, &[wanted], out, s);
    }

    /// The same for several inputs; their logits are appended to `out` one after the other.
    pub fn logits_batch(&self, xs: &[&SparseInput], head: Head, wanted: &[&[u16]], out: &mut Vec<f32>, s: &mut Scratch) {
        for (xs, wanted) in xs.chunks(MAX_BATCH).zip(wanted.chunks(MAX_BATCH)) {
            self.body.run(xs, s);
            self.project.run(&s.h, &mut s.a, &mut s.q);
            let h = &self.heads[head as usize];
            h.hidden.run(&s.a, &mut s.b, &mut s.q);
            gelu(&mut s.b);
            let n = s.b.len() / xs.len();
            for (b, wanted) in s.b.chunks_exact(n).zip(wanted) {
                out.extend(wanted.iter().map(|&i| {
                    let i = i as usize;
                    row_f32(&h.out[i * n..(i + 1) * n], h.out_bias[i], b)
                }));
            }
        }
    }
}

/// Schupfen (three 56-way heads, concatenated) or a Tichu call (two logits).
pub struct SmallNet {
    body: Body,
    heads: Vec<Linear>,
}

impl SmallNet {
    pub fn load(w: &Weights, net: &str, features: usize, decile: usize) -> Result<Self, String> {
        let names: &[&str] = match net {
            "schupfen" => &["head_to_next", "head_to_partner", "head_to_previous"],
            "tichu" => &["out"],
            _ => &["net.4"],
        };
        Ok(SmallNet {
            body: Body::load(w, net, &format!("{net}."), features, decile, false)?,
            heads: names.iter().map(|n| Linear::load(w, &format!("{net}.{n}"), false)).collect::<Result<_, _>>()?,
        })
    }

    pub fn logits(&self, x: &SparseInput, out: &mut Vec<f32>, s: &mut Scratch) {
        self.body.run(&[x], s);
        out.clear();
        for h in &self.heads {
            h.run(&s.h, &mut s.a, &mut s.q);
            out.extend_from_slice(&s.a);
        }
    }
}
