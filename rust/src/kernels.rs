//! Matrix-vector kernels, picked once per process for the CPU it runs on.
//!
//! `y[r] = dot(w[r], x) + b[r]` for a row-major weight matrix. The compressed
//! variant holds i8 weights (one scale per row) and quantises each input vector to
//! unsigned integers on the fly, so an answer never depends on what else runs.

use std::arch::x86_64::*;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Isa {
    Avx512Vnni,
    Avx2,
}

pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let forced = std::env::var("TICHU_ISA").unwrap_or_default();
        let wide = is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni");
        if wide && forced != "avx2" {
            return Isa::Avx512Vnni;
        }
        assert!(
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            "this service needs a CPU with AVX2 and FMA"
        );
        Isa::Avx2
    })
}

/// Largest quantised input value. Without VNNI the kernel adds two products in 16
/// bits, which only 7-bit inputs cannot overflow.
fn input_levels(isa: Isa) -> f32 {
    match isa {
        Isa::Avx512Vnni => 255.0,
        Isa::Avx2 => 127.0,
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d)))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
    let n = w.len().min(x.len());
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, a) in acc.iter_mut().enumerate() {
            let at = i + 8 * k;
            *a = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(at)), _mm256_loadu_ps(xp.add(at)), *a);
        }
        i += 32;
    }
    let mut sum = hsum_ps(_mm256_add_ps(
        _mm256_add_ps(acc[0], acc[1]),
        _mm256_add_ps(acc[2], acc[3]),
    ));
    while i < n {
        sum += w[i] * x[i];
        i += 1;
    }
    sum
}

pub fn matvec_f32(w: &[f32], bias: &[f32], x: &[f32], y: &mut [f32]) {
    isa(); // asserts AVX2 + FMA
    for (r, out) in y.iter_mut().enumerate() {
        *out = unsafe { dot_f32(&w[r * x.len()..(r + 1) * x.len()], x) } + bias[r];
    }
}

pub fn row_f32(w: &[f32], bias: f32, x: &[f32]) -> f32 {
    isa();
    unsafe { dot_f32(w, x) + bias }
}

/// `y += c * w`, for adding one input column of the (transposed) first layer.
#[inline(always)]
pub fn axpy(y: &mut [f32], c: f32, w: &[f32]) {
    for (a, b) in y.iter_mut().zip(w) {
        *a += c * *b;
    }
}

// ---- compressed -------------------------------------------------------------

/// Weights as i8, rows padded to a multiple of 64 columns.
pub struct QuantMatrix {
    pub cols: usize,
    padded: usize,
    w: Vec<i8>,
    scale: Vec<f32>,
    row_sum: Vec<i32>,
    bias: Vec<f32>,
}

impl QuantMatrix {
    pub fn new(w: &[f32], bias: &[f32], cols: usize) -> Self {
        let rows = bias.len();
        let padded = cols.div_ceil(64) * 64;
        let mut q = QuantMatrix {
            cols,
            padded,
            w: vec![0; rows * padded],
            scale: vec![0.0; rows],
            row_sum: vec![0; rows],
            bias: bias.to_vec(),
        };
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let peak = row.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
            let scale = peak / 127.0;
            q.scale[r] = scale;
            for (c, v) in row.iter().enumerate() {
                let i = (v / scale).round() as i8;
                q.w[r * padded + c] = i;
                q.row_sum[r] += i as i32;
            }
        }
        q
    }

    /// `scratch` is reused between calls.
    pub fn matvec(&self, x: &[f32], y: &mut [f32], scratch: &mut Vec<u8>) {
        let isa = isa();
        scratch.clear();
        scratch.resize(self.padded, 0);
        let (lo, hi) = unsafe { min_max(x) };
        let (lo, hi) = (lo.min(0.0), hi.max(0.0));
        let levels = input_levels(isa);
        let step = ((hi - lo) / levels).max(1e-12);
        let zero = (-lo / step).round_ties_even();
        unsafe { quantise(x, 1.0 / step, zero, levels, scratch) };
        let zero = zero as i32;
        let mut r = 0;
        let rows = y.len();
        while r < rows {
            let n = (rows - r).min(4);
            let mut sums = [0i32; 4];
            let block = &self.w[r * self.padded..(r + n) * self.padded];
            unsafe {
                match isa {
                    Isa::Avx512Vnni if n == 4 => dot4_vnni(block, scratch, &mut sums),
                    _ => {
                        for k in 0..n {
                            let row = &block[k * self.padded..(k + 1) * self.padded];
                            sums[k] = match isa {
                                Isa::Avx512Vnni => dot_vnni(row, scratch),
                                Isa::Avx2 => dot_avx2(row, scratch),
                            };
                        }
                    }
                }
            }
            for k in 0..n {
                let i = r + k;
                y[i] = step * self.scale[i] * (sums[k] - zero * self.row_sum[i]) as f32 + self.bias[i];
            }
            r += n;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn min_max(x: &[f32]) -> (f32, f32) {
    let mut lo = _mm256_set1_ps(f32::INFINITY);
    let mut hi = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut chunks = x.chunks_exact(8);
    for c in &mut chunks {
        let v = _mm256_loadu_ps(c.as_ptr());
        lo = _mm256_min_ps(lo, v);
        hi = _mm256_max_ps(hi, v);
    }
    let (mut a, mut b) = ([0f32; 8], [0f32; 8]);
    _mm256_storeu_ps(a.as_mut_ptr(), lo);
    _mm256_storeu_ps(b.as_mut_ptr(), hi);
    let rest = chunks.remainder();
    (
        a.iter().chain(rest).fold(f32::INFINITY, |m, v| m.min(*v)),
        b.iter().chain(rest).fold(f32::NEG_INFINITY, |m, v| m.max(*v)),
    )
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantise(x: &[f32], inv: f32, zero: f32, levels: f32, out: &mut [u8]) {
    for (q, v) in out.iter_mut().zip(x) {
        *q = (v * inv + zero).round_ties_even().clamp(0.0, levels) as i32 as u8;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot4_vnni(w: &[i8], x: &[u8], out: &mut [i32; 4]) {
    let n = x.len();
    let mut acc = [_mm512_setzero_si512(); 4];
    let mut i = 0;
    while i < n {
        let v = _mm512_loadu_si512(x.as_ptr().add(i) as *const _);
        for (k, a) in acc.iter_mut().enumerate() {
            *a = _mm512_dpbusd_epi32(*a, v, _mm512_loadu_si512(w.as_ptr().add(k * n + i) as *const _));
        }
        i += 64;
    }
    for k in 0..4 {
        out[k] = _mm512_reduce_add_epi32(acc[k]);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dot_vnni(w: &[i8], x: &[u8]) -> i32 {
    let mut acc = _mm512_setzero_si512();
    for (a, b) in w.chunks_exact(64).zip(x.chunks_exact(64)) {
        acc = _mm512_dpbusd_epi32(
            acc,
            _mm512_loadu_si512(b.as_ptr() as *const _),
            _mm512_loadu_si512(a.as_ptr() as *const _),
        );
    }
    _mm512_reduce_add_epi32(acc)
}

#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(w: &[i8], x: &[u8]) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    for (p, q) in w.chunks_exact(64).zip(x.chunks_exact(64)) {
        let m0 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(q.as_ptr() as *const _),
            _mm256_loadu_si256(p.as_ptr() as *const _),
        );
        let m1 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(q.as_ptr().add(32) as *const _),
            _mm256_loadu_si256(p.as_ptr().add(32) as *const _),
        );
        a = _mm256_add_epi32(a, _mm256_madd_epi16(m0, ones));
        b = _mm256_add_epi32(b, _mm256_madd_epi16(m1, ones));
    }
    let s = _mm256_add_epi32(a, b);
    let mut t = [0i32; 8];
    _mm256_storeu_si256(t.as_mut_ptr() as *mut _, s);
    t.iter().sum()
}

// ---- activations --------------------------------------------------------------

/// exp for non-positive inputs (Cephes polynomial, about 1 ulp).
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_9e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 1.666_666_5e-1);
    p = p.mul_add(r, 0.5);
    let p = (p * r).mul_add(r, r) + 1.0;
    p * f32::from_bits((((n as i32) + 127) << 23) as u32)
}

/// Exact-form GELU, `x * Phi(x)`, with erf to 1.5e-7 (Abramowitz-Stegun 7.1.26).
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_avx2(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        let x = *v;
        let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / z.mul_add(0.327_591_1, 1.0);
        let mut p = 1.061_405_4f32;
        p = p.mul_add(t, -1.453_152_1);
        p = p.mul_add(t, 1.421_413_8);
        p = p.mul_add(t, -0.284_496_72);
        p = p.mul_add(t, 0.254_829_6);
        let tail = 0.5 * p * t * exp_neg(-z * z); // 1 - Phi(|x|)
        *v = if x >= 0.0 { x - x * tail } else { x * tail };
    }
}

pub fn gelu(xs: &mut [f32]) {
    isa();
    unsafe { gelu_avx2(xs) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_avx2(x: &[f32], gain: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mut sums = [0f32; 16];
    for c in x.chunks_exact(16) {
        for (s, v) in sums.iter_mut().zip(c) {
            *s += v;
        }
    }
    let mean = sums.iter().sum::<f32>() / n;
    let mut sq = [0f32; 16];
    for c in x.chunks_exact(16) {
        for (s, v) in sq.iter_mut().zip(c) {
            let d = v - mean;
            *s = d.mul_add(d, *s);
        }
    }
    let inv = 1.0 / (sq.iter().sum::<f32>() / n + 1e-5).sqrt();
    for (((o, v), g), b) in out.iter_mut().zip(x).zip(gain).zip(bias) {
        *o = ((v - mean) * inv).mul_add(*g, *b);
    }
}

/// Layer norm over a vector whose length is a multiple of 16.
pub fn layer_norm(x: &[f32], gain: &[f32], bias: &[f32], out: &mut [f32]) {
    assert!(x.len() % 16 == 0);
    isa();
    unsafe { layer_norm_avx2(x, gain, bias, out) }
}
