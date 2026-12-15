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

/// Largest batch one call takes.
pub const MAX_BATCH: usize = 64;

/// Inputs use 7 bits on every CPU: the AVX2 kernel adds two products in 16 bits,
/// which 8-bit inputs would overflow, and every CPU must give the same answers.
const INPUT_LEVELS: f32 = 127.0;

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

/// `y[i] = w x[i] + bias` for a batch of inputs, stored back to back. Weight rows
/// are walked in small blocks so a whole batch reads them once from far memory.
pub fn matmul_f32(w: &[f32], bias: &[f32], x: &[f32], y: &mut [f32]) {
    isa(); // asserts AVX2 + FMA
    let rows = bias.len();
    let cols = w.len() / rows;
    let batch = x.len() / cols;
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        for i in 0..batch {
            y[i * rows + r] = unsafe { dot_f32(row, &x[i * cols..(i + 1) * cols]) } + bias[r];
        }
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

/// i8 weights in panels of 16 rows: 64 bytes hold 4 neighbouring columns of each
/// of the 16 rows, so one input 4-byte group is multiplied into 16 outputs at once.
pub struct QuantMatrix {
    pub cols: usize,
    rows: usize,
    groups: usize,
    w: Vec<i8>,
    scale: Vec<f32>,
    row_sum: Vec<i32>,
    bias: Vec<f32>,
}

impl QuantMatrix {
    pub fn new(w: &[f32], bias: &[f32], cols: usize) -> Self {
        let rows = bias.len();
        assert!(rows % 16 == 0, "compressed layers have a multiple of 16 outputs");
        let groups = cols.div_ceil(4);
        let mut q = QuantMatrix {
            cols,
            rows,
            groups,
            w: vec![0; rows * groups * 4],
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
                q.w[(r / 16) * groups * 64 + (c / 4) * 64 + (r % 16) * 4 + c % 4] = i;
                q.row_sum[r] += i as i32;
            }
        }
        q
    }

    /// A batch of inputs stored back to back; `scratch` is reused between calls.
    pub fn matmul(&self, x: &[f32], y: &mut [f32], scratch: &mut Vec<u8>) {
        let isa = isa();
        let batch = x.len() / self.cols;
        let stride = self.groups * 4;
        assert!(batch <= MAX_BATCH && y.len() == batch * self.rows);
        scratch.clear();
        scratch.resize(stride * batch, 0);
        let mut scales = [(0f32, 0i32); MAX_BATCH];
        for i in 0..batch {
            let xi = &x[i * self.cols..(i + 1) * self.cols];
            let (lo, hi) = unsafe { min_max(xi) };
            let (lo, hi) = (lo.min(0.0), hi.max(0.0));
            let step = ((hi - lo) / INPUT_LEVELS).max(1e-12);
            let zero = (-lo / step).round_ties_even();
            let q = &mut scratch[i * stride..(i + 1) * stride];
            unsafe { quantise(xi, 1.0 / step, zero, INPUT_LEVELS, q) };
            scales[i] = (step, zero as i32);
        }
        for panel in 0..self.rows / 16 {
            let w = &self.w[panel * stride * 16..(panel + 1) * stride * 16];
            let mut i = 0;
            while i < batch {
                let mut sums = [[0i32; 16]; 8];
                let x = &scratch[i * stride..];
                let left = batch - i;
                let n = unsafe {
                    match isa {
                        Isa::Avx512Vnni if left >= 8 => tile_vnni::<8>(w, x, stride, &mut sums),
                        Isa::Avx512Vnni if left >= 4 => tile_vnni::<4>(w, x, stride, &mut sums),
                        Isa::Avx512Vnni if left >= 2 => tile_vnni::<2>(w, x, stride, &mut sums),
                        Isa::Avx512Vnni => tile_vnni::<1>(w, x, stride, &mut sums),
                        Isa::Avx2 if left >= 4 => tile_avx2::<4>(w, x, stride, &mut sums),
                        Isa::Avx2 if left >= 2 => tile_avx2::<2>(w, x, stride, &mut sums),
                        Isa::Avx2 => tile_avx2::<1>(w, x, stride, &mut sums),
                    }
                };
                for (k, sums) in sums[..n].iter().enumerate() {
                    let (step, zero) = scales[i + k];
                    let at = panel * 16;
                    let out = &mut y[(i + k) * self.rows + at..][..16];
                    let (scale, row_sum, bias) =
                        (&self.scale[at..at + 16], &self.row_sum[at..at + 16], &self.bias[at..at + 16]);
                    for j in 0..16 {
                        out[j] = step * scale[j] * (sums[j] - zero * row_sum[j]) as f32 + bias[j];
                    }
                }
                i += n;
            }
        }
    }
}

/// One weight panel times `N` inputs. The columns are split over two sums per input
/// when there are few inputs, because one multiply-add takes several cycles.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile_vnni<const N: usize>(w: &[i8], x: &[u8], stride: usize, out: &mut [[i32; 16]; 8]) -> usize {
    assert!(x.len() >= N * stride && w.len() == stride * 16);
    let groups = stride / 4;
    let split = if N >= 4 { 1 } else { 4 };
    let mut acc = [[_mm512_setzero_si512(); 4]; N];
    let mut g = 0;
    while g + split <= groups {
        for s in 0..split {
            let panel = _mm512_loadu_si512(w.as_ptr().add((g + s) * 64) as *const _);
            for (k, a) in acc.iter_mut().enumerate() {
                let v = (x.as_ptr().add(k * stride + (g + s) * 4) as *const i32).read_unaligned();
                a[s] = _mm512_dpbusd_epi32(a[s], _mm512_set1_epi32(v), panel);
            }
        }
        g += split;
    }
    debug_assert!(g == groups);
    for (a, o) in acc.iter().zip(out) {
        let t = _mm512_add_epi32(_mm512_add_epi32(a[0], a[1]), _mm512_add_epi32(a[2], a[3]));
        _mm512_storeu_si512(o.as_mut_ptr() as *mut _, t);
    }
    N
}

#[target_feature(enable = "avx2")]
unsafe fn tile_avx2<const N: usize>(w: &[i8], x: &[u8], stride: usize, out: &mut [[i32; 16]; 8]) -> usize {
    assert!(x.len() >= N * stride && w.len() == stride * 16);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_si256(); 2]; N];
    for g in 0..stride / 4 {
        let p = w.as_ptr().add(g * 64);
        for (k, a) in acc.iter_mut().enumerate() {
            let v = (x.as_ptr().add(k * stride + g * 4) as *const i32).read_unaligned();
            let v = _mm256_set1_epi32(v);
            for (h, a) in a.iter_mut().enumerate() {
                let m = _mm256_maddubs_epi16(v, _mm256_loadu_si256(p.add(32 * h) as *const _));
                *a = _mm256_add_epi32(*a, _mm256_madd_epi16(m, ones));
            }
        }
    }
    for (a, o) in acc.iter().zip(out) {
        _mm256_storeu_si256(o.as_mut_ptr() as *mut _, a[0]);
        _mm256_storeu_si256(o.as_mut_ptr().add(8) as *mut _, a[1]);
    }
    N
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
    p * f32::from_bits(((unsafe { n.to_int_unchecked::<i32>() } + 127) << 23) as u32)
}

/// Exact-form GELU, `x * Phi(x)`, with erf to 1.5e-7 (Abramowitz-Stegun 7.1.26).
#[inline(always)]
fn gelu_one(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / z.mul_add(0.327_591_1, 1.0);
    let mut p = 1.061_405_4f32;
    p = p.mul_add(t, -1.453_152_1);
    p = p.mul_add(t, 1.421_413_8);
    p = p.mul_add(t, -0.284_496_72);
    p = p.mul_add(t, 0.254_829_6);
    let tail = 0.5 * p * t * exp_neg(-z * z); // 1 - Phi(|x|)
    if x >= 0.0 { x - x * tail } else { x * tail }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_avx2(xs: &mut [f32]) {
    xs.iter_mut().for_each(|v| *v = gelu_one(*v));
}

#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn gelu_avx512(xs: &mut [f32]) {
    for c in xs.chunks_exact_mut(16) {
        c.iter_mut().for_each(|v| *v = gelu_one(*v));
    }
    xs.chunks_exact_mut(16).into_remainder().iter_mut().for_each(|v| *v = gelu_one(*v));
}

pub fn gelu(xs: &mut [f32]) {
    match isa() {
        Isa::Avx512Vnni => unsafe { gelu_avx512(xs) },
        Isa::Avx2 => unsafe { gelu_avx2(xs) },
    }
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
