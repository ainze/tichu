//! The four served networks: the policy (play, Wish and Dragon heads), Schupfen,
//! and the two Tichu calls. All share one shape: a sparse first layer, residual
//! blocks (or plain layers), then linear heads.

use crate::kernels::{axpy, gelu, layer_norm, matmul_f32, row_f32, QuantMatrix, MAX_BATCH};
use crate::actions::PLAY_ACTIONS;
use crate::features::FEATURES;
use std::collections::HashMap;
use std::sync::Arc;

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

    /// Small random nets of the served layout, stamped with this build's versions: for
    /// tests and for running the service without a trained export. They play legal
    /// moves, badly.
    pub fn random(seed: u64) -> Self {
        use crate::actions::ACTION_SPACE_VERSION;
        use crate::features::FEATURIZER_VERSION;
        let mut state = seed | 1;
        let mut tensors = HashMap::new();
        let mut put = |name: String, shape: Vec<usize>| {
            let fan_in = *shape.last().unwrap_or(&1) as f32;
            let data = (0..shape.iter().product::<usize>())
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 / fan_in.sqrt()
                })
                .collect();
            tensors.insert(name, Tensor { shape, data });
        };
        const HIDDEN: usize = 32;
        const SKILL: usize = 4;
        let layer = |put: &mut dyn FnMut(String, Vec<usize>), name: &str, outputs: usize, inputs: usize| {
            put(format!("{name}.weight"), vec![outputs, inputs]);
            put(format!("{name}.bias"), vec![outputs]);
        };
        let body = |put: &mut dyn FnMut(String, Vec<usize>), net: &str, prefix: &str, mask: usize| {
            put(format!("{net}.skill.embedding.weight"), vec![10, SKILL]);
            layer(put, &format!("{prefix}net.0"), HIDDEN, FEATURES + SKILL + mask);
            layer(put, &format!("{prefix}net.2"), HIDDEN, HIDDEN);
        };
        body(&mut put, "policy", "policy.trunk.", PLAY_ACTIONS);
        layer(&mut put, "policy.trunk.output_proj", HIDDEN, HIDDEN);
        for (head, outputs) in [("play", PLAY_ACTIONS), ("wish", 14), ("dragon_assignment", 2)] {
            layer(&mut put, &format!("policy.heads.{head}.net.0"), HIDDEN, HIDDEN);
            layer(&mut put, &format!("policy.heads.{head}.net.2"), outputs, HIDDEN);
        }
        for (net, heads, outputs) in [
            ("schupfen", &["head_to_next", "head_to_partner", "head_to_previous"][..], 56),
            ("tichu", &["out"][..], 2),
            ("grand", &["net.4"][..], 2),
        ] {
            body(&mut put, net, &format!("{net}."), 0);
            for h in heads {
                layer(&mut put, &format!("{net}.{h}"), outputs, HIDDEN);
            }
        }
        let metadata = [
            ("featurizer_version", FEATURIZER_VERSION),
            ("action_space_version", ACTION_SPACE_VERSION),
            ("use_legal_mask", "1"),
        ];
        Weights { tensors, metadata: metadata.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect() }
    }

    /// Write in the safetensors format `load` reads.
    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        let mut names: Vec<&String> = self.tensors.keys().collect();
        names.sort();
        let mut head = serde_json::Map::new();
        head.insert("__metadata__".into(), serde_json::json!(self.metadata));
        let (mut body, mut at) = (Vec::new(), 0usize);
        for name in names {
            let t = &self.tensors[name];
            let end = at + t.data.len() * 4;
            head.insert(
                name.clone(),
                serde_json::json!({"dtype": "F32", "shape": t.shape, "data_offsets": [at, end]}),
            );
            body.extend(t.data.iter().flat_map(|x| x.to_le_bytes()));
            at = end;
        }
        let mut head = serde_json::to_vec(&head).map_err(|e| e.to_string())?;
        head.resize(head.len().div_ceil(8) * 8, b' ');
        let mut raw = (head.len() as u64).to_le_bytes().to_vec();
        raw.extend(head);
        raw.extend(body);
        std::fs::write(path, raw).map_err(|e| format!("{}: {e}", path.display()))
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

/// The first layer, stored by input column. Its inputs are features | Skill
/// Embedding | legal mask; the embedding is constant per Skill Decile, so it is
/// folded into one bias per decile.
struct SparseLayer {
    columns: Vec<f32>,
    /// [decile]
    bias: Vec<Vec<f32>>,
    outputs: usize,
    features: usize,
    skill_dim: usize,
}

impl SparseLayer {
    fn load(w: &Weights, name: &str, skill: &str) -> Result<Self, String> {
        let m = w.get(&format!("{name}.weight"))?;
        let emb = w.get(skill)?;
        let (outputs, inputs) = (m.shape[0], m.shape[1]);
        let (deciles, skill_dim) = (emb.shape[0], emb.shape[1]);
        if inputs < FEATURES + skill_dim || inputs > FEATURES + skill_dim + PLAY_ACTIONS {
            return Err(format!("{name} takes {inputs} inputs, not {FEATURES} features"));
        }
        let mut columns = vec![0.0; outputs * inputs];
        for r in 0..outputs {
            for c in 0..inputs {
                columns[c * outputs + r] = m.data[r * inputs + c];
            }
        }
        let bias = (0..deciles)
            .map(|d| {
                let mut bias = w.get(&format!("{name}.bias"))?.data.clone();
                for k in 0..skill_dim {
                    let c = FEATURES + k;
                    axpy(&mut bias, emb.data[d * skill_dim + k], &columns[c * outputs..(c + 1) * outputs]);
                }
                Ok(bias)
            })
            .collect::<Result<_, String>>()?;
        Ok(SparseLayer { columns, bias, outputs, features: FEATURES, skill_dim })
    }

    /// Appends the output of one input to `y`.
    fn run(&self, x: &SparseInput, decile: usize, y: &mut Vec<f32>) {
        let start = y.len();
        y.extend_from_slice(&self.bias[decile]);
        let y = &mut y[start..];
        for (i, v) in x.index.iter().zip(&x.value) {
            let i = *i as usize;
            let c = if i >= self.features { i + self.skill_dim } else { i };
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
    first: Arc<SparseLayer>,
    blocks: Vec<Block>,
    plain: Option<Linear>,
}

impl Body {
    fn load(w: &Weights, net: &str, prefix: &str, compressed: bool) -> Result<Self, String> {
        let skill = format!("{net}.skill.embedding.weight");
        let residual = w.has(&format!("{prefix}input_proj.weight"));
        let first_name = if residual { format!("{prefix}input_proj") } else { format!("{prefix}net.0") };
        let first = Arc::new(SparseLayer::load(w, &first_name, &skill)?);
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
        Ok(Body { first, blocks, plain })
    }

    /// Leaves the body's output in `s.h`.
    fn run(&self, xs: &[&SparseInput], decile: usize, s: &mut Scratch) {
        s.h.clear();
        for x in xs {
            self.first.run(x, decile, &mut s.h);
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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

/// One row of a batch: the input, and which outputs of which head to return.
pub struct Query<'a> {
    pub input: &'a SparseInput,
    pub head: Head,
    pub wanted: &'a [u16],
}

impl Policy {
    pub fn load(w: &Weights, compressed: bool) -> Result<Self, String> {
        let head = |name: &str| -> Result<PolicyHead, String> {
            let out = format!("policy.heads.{name}.net.2");
            Ok(PolicyHead {
                hidden: Linear::load(w, &format!("policy.heads.{name}.net.0"), compressed)?,
                out: w.get(&format!("{out}.weight"))?.data.clone(),
                out_bias: w.get(&format!("{out}.bias"))?.data.clone(),
            })
        };
        Ok(Policy {
            body: Body::load(w, "policy", "policy.trunk.", compressed)?,
            project: Linear::load(w, "policy.trunk.output_proj", compressed)?,
            heads: [head("play")?, head("wish")?, head("dragon_assignment")?],
        })
    }

    /// The int8 copy, for play-outs only. It shares the first layer, which stays full.
    pub fn compressed(w: &Weights, full: &Policy) -> Result<Self, String> {
        let mut net = Policy::load(w, true)?;
        net.body.first = full.body.first.clone();
        Ok(net)
    }

    /// The wanted logits of every row, one row after the other.
    pub fn logits(&self, rows: &[Query], decile: usize, out: &mut Vec<f32>, s: &mut Scratch) {
        out.clear();
        for rows in rows.chunks(MAX_BATCH) {
            let inputs: Vec<_> = rows.iter().map(|r| r.input).collect();
            self.body.run(&inputs, decile, s);
            self.project.run(&s.h, &mut s.a, &mut s.q);
            let width = s.a.len() / rows.len();
            let start = out.len();
            out.resize(start + rows.iter().map(|r| r.wanted.len()).sum::<usize>(), 0.0);
            for (k, head) in self.heads.iter().enumerate() {
                s.h.clear();
                for (row, a) in rows.iter().zip(s.a.chunks_exact(width)) {
                    if row.head as usize == k {
                        s.h.extend_from_slice(a);
                    }
                }
                if s.h.is_empty() {
                    continue;
                }
                head.hidden.run(&s.h, &mut s.b, &mut s.q);
                gelu(&mut s.b);
                let n = head.out.len() / head.out_bias.len();
                let mut hidden = s.b.chunks_exact(n);
                let mut at = start;
                for row in rows {
                    let logits = &mut out[at..at + row.wanted.len()];
                    at += row.wanted.len();
                    if row.head as usize != k {
                        continue;
                    }
                    let h = hidden.next().unwrap();
                    for (y, i) in logits.iter_mut().zip(row.wanted) {
                        let i = *i as usize;
                        *y = row_f32(&head.out[i * n..(i + 1) * n], head.out_bias[i], h);
                    }
                }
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
    pub fn load(w: &Weights, net: &str) -> Result<Self, String> {
        let names: &[&str] = match net {
            "schupfen" => &["head_to_next", "head_to_partner", "head_to_previous"],
            "tichu" => &["out"],
            _ => &["net.4"],
        };
        Ok(SmallNet {
            body: Body::load(w, net, &format!("{net}."), false)?,
            heads: names
                .iter()
                .map(|n| Linear::load(w, &format!("{net}.{n}"), false))
                .collect::<Result<_, _>>()?,
        })
    }

    /// All logits of every row, one row after the other.
    pub fn logits(&self, rows: &[&SparseInput], decile: usize, out: &mut Vec<f32>, s: &mut Scratch) {
        out.clear();
        for rows in rows.chunks(MAX_BATCH) {
            self.body.run(rows, decile, s);
            let outs: Vec<Vec<f32>> = self
                .heads
                .iter()
                .map(|h| {
                    let mut y = Vec::new();
                    h.run(&s.h, &mut y, &mut s.q);
                    y
                })
                .collect();
            for i in 0..rows.len() {
                for y in &outs {
                    let n = y.len() / rows.len();
                    out.extend_from_slice(&y[i * n..(i + 1) * n]);
                }
            }
        }
    }
}
