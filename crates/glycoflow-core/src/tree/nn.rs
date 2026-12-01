//! Dense f32 building blocks of the tree network: a blocked matrix product, layer norm, softmax, attention over a cache.
//!
//! Every output element is a sum over the input dimension in index order, whatever the number of rows, so a conformer's
//! result does not depend on how many others share its batch (bit for bit).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::vmath::gelu_inplace;
use crate::vmath::{exp_inplace, silu_inplace};

/// `a * b + c`, fused where the hardware has it (wasm32 and plain x86_64 have no cheap fused multiply-add).
#[inline(always)]
pub(crate) fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Columns per output panel of the matrix product (four f32x4 vectors).
pub(crate) const NR: usize = 16;

/// Weights [k, n] packed into panels of `NR` columns, each panel k rows of `NR` contiguous floats (the last panel padded
/// with zeros): the matrix product reads a panel strictly sequentially.
pub(crate) fn pack_panels(w: impl Fn(usize, usize) -> f32, k: usize, n: usize) -> Vec<f32> {
    let panels = n.div_ceil(NR);
    let mut out = vec![0f32; panels * k * NR];
    for p in 0..panels {
        for kk in 0..k {
            for c in 0..NR {
                let o = p * NR + c;
                if o < n {
                    out[(p * k + kk) * NR + c] = w(kk, o);
                }
            }
        }
    }
    out
}

/// One tile of `MR` rows by `NR` columns: `acc = bias + a[rows, :] @ panel`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tile<const MR: usize>(
    a: &[f32],
    i0: usize,
    k: usize,
    panel: &[f32],
    bias: &[f32; NR],
) -> [[f32; NR]; MR] {
    use core::arch::aarch64::*;
    assert!(a.len() >= (i0 + MR) * k && panel.len() >= k * NR);
    // SAFETY: the loads stay inside `a` (rows i0..i0+MR of k floats) and `panel` (k rows of NR floats), asserted above.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 4]; MR];
        for row in acc.iter_mut() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = vld1q_f32(bias.as_ptr().add(4 * c));
            }
        }
        let ap = a.as_ptr();
        let wp = panel.as_ptr();
        let mut kk = 0;
        while kk + 4 <= k {
            let mut av = [vdupq_n_f32(0.0); MR];
            for r in 0..MR {
                av[r] = vld1q_f32(ap.add((i0 + r) * k + kk));
            }
            macro_rules! step {
                ($lane:literal) => {{
                    let wk = wp.add((kk + $lane) * NR);
                    let b = [
                        vld1q_f32(wk),
                        vld1q_f32(wk.add(4)),
                        vld1q_f32(wk.add(8)),
                        vld1q_f32(wk.add(12)),
                    ];
                    for r in 0..MR {
                        for c in 0..4 {
                            acc[r][c] = vfmaq_laneq_f32::<$lane>(acc[r][c], b[c], av[r]);
                        }
                    }
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            kk += 4;
        }
        while kk < k {
            let wk = wp.add(kk * NR);
            let b = [
                vld1q_f32(wk),
                vld1q_f32(wk.add(4)),
                vld1q_f32(wk.add(8)),
                vld1q_f32(wk.add(12)),
            ];
            for r in 0..MR {
                let x = vdupq_n_f32(*ap.add((i0 + r) * k + kk));
                for c in 0..4 {
                    acc[r][c] = vfmaq_f32(acc[r][c], b[c], x);
                }
            }
            kk += 1;
        }
        let mut out = [[0f32; NR]; MR];
        for r in 0..MR {
            for c in 0..4 {
                vst1q_f32(out[r].as_mut_ptr().add(4 * c), acc[r][c]);
            }
        }
        out
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn tile<const MR: usize>(
    a: &[f32],
    i0: usize,
    k: usize,
    panel: &[f32],
    bias: &[f32; NR],
) -> [[f32; NR]; MR] {
    use core::arch::wasm32::*;
    assert!(a.len() >= (i0 + MR) * k && panel.len() >= k * NR);
    // SAFETY: as for the NEON kernel
    unsafe {
        let mut acc = [[f32x4_splat(0.0); 4]; MR];
        for row in acc.iter_mut() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = v128_load(bias.as_ptr().add(4 * c) as *const v128);
            }
        }
        let ap = a.as_ptr();
        let wp = panel.as_ptr();
        for kk in 0..k {
            let wk = wp.add(kk * NR);
            let b = [
                v128_load(wk as *const v128),
                v128_load(wk.add(4) as *const v128),
                v128_load(wk.add(8) as *const v128),
                v128_load(wk.add(12) as *const v128),
            ];
            for r in 0..MR {
                let x = f32x4_splat(*ap.add((i0 + r) * k + kk));
                for c in 0..4 {
                    acc[r][c] = f32x4_add(acc[r][c], f32x4_mul(x, b[c]));
                }
            }
        }
        let mut out = [[0f32; NR]; MR];
        for r in 0..MR {
            for c in 0..4 {
                v128_store(out[r].as_mut_ptr().add(4 * c) as *mut v128, acc[r][c]);
            }
        }
        out
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline(always)]
fn tile<const MR: usize>(
    a: &[f32],
    i0: usize,
    k: usize,
    panel: &[f32],
    bias: &[f32; NR],
) -> [[f32; NR]; MR] {
    assert!(a.len() >= (i0 + MR) * k && panel.len() >= k * NR);
    let mut acc = [*bias; MR];
    for kk in 0..k {
        let wr = &panel[kk * NR..(kk + 1) * NR];
        for r in 0..MR {
            let av = a[(i0 + r) * k + kk];
            for c in 0..NR {
                acc[r][c] = fmadd(av, wr[c], acc[r][c]);
            }
        }
    }
    acc
}

/// `out[m, n] = a[m, k] @ w + bias` for `w` packed by [`pack_panels`] (all row-major). Every output element is the bias
/// plus the sum over k in index order whatever `m` is, so a row's result does not depend on the other rows.
pub(crate) fn gemm(
    a: &[f32],
    m: usize,
    k: usize,
    wp: &[f32],
    n: usize,
    bias: &[f32],
    out: &mut [f32],
) {
    assert!(
        a.len() >= m * k
            && wp.len() == n.div_ceil(NR) * k * NR
            && out.len() >= m * n
            && bias.len() == n
    );
    for p in 0..n.div_ceil(NR) {
        let j0 = p * NR;
        let width = NR.min(n - j0);
        let mut b = [0f32; NR];
        b[..width].copy_from_slice(&bias[j0..j0 + width]);
        let panel = &wp[p * k * NR..(p + 1) * k * NR];
        let mut i0 = 0;
        while i0 + 4 <= m {
            store(&tile::<4>(a, i0, k, panel, &b), i0, n, j0, width, out);
            i0 += 4;
        }
        match m - i0 {
            3 => store(&tile::<3>(a, i0, k, panel, &b), i0, n, j0, width, out),
            2 => store(&tile::<2>(a, i0, k, panel, &b), i0, n, j0, width, out),
            1 => store(&tile::<1>(a, i0, k, panel, &b), i0, n, j0, width, out),
            _ => {}
        }
    }
}

fn store<const MR: usize>(
    acc: &[[f32; NR]; MR],
    i0: usize,
    n: usize,
    j0: usize,
    width: usize,
    out: &mut [f32],
) {
    for (r, row) in acc.iter().enumerate() {
        out[(i0 + r) * n + j0..(i0 + r) * n + j0 + width].copy_from_slice(&row[..width]);
    }
}

/// `nn.Linear` with its weight packed into panels (see [`pack_panels`]).
#[derive(Clone, Debug)]
pub(crate) struct Lin {
    pub wp: Vec<f32>,
    pub b: Vec<f32>,
    pub k: usize,
    pub n: usize,
}

impl Lin {
    /// From a PyTorch weight `[out = n, in = k]` (row-major) and a bias `[n]`.
    pub fn from_torch(weight: &[f32], b: Vec<f32>, k: usize, n: usize) -> Self {
        Self {
            wp: pack_panels(|kk, o| weight[o * k + kk], k, n),
            b,
            k,
            n,
        }
    }

    /// `x[m, k] -> out[m, n]`
    pub fn run(&self, x: &[f32], m: usize, out: &mut [f32]) {
        gemm(x, m, self.k, &self.wp, self.n, &self.b, out);
    }

    pub fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * self.n];
        self.run(x, m, &mut out);
        out
    }
}

/// `nn.LayerNorm` (eps 1e-5, affine).
#[derive(Clone, Debug)]
pub(crate) struct Ln {
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

const LN_EPS: f32 = 1e-5;

/// Two-pass layer norm of every row of `x[m, d]` (no affine), written to `out`.
pub(crate) fn norm_rows(x: &[f32], m: usize, d: usize, out: &mut [f32]) {
    for i in 0..m {
        let row = &x[i * d..(i + 1) * d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let rstd = 1.0 / (var + LN_EPS).sqrt();
        for (o, v) in out[i * d..(i + 1) * d].iter_mut().zip(row) {
            *o = (v - mean) * rstd;
        }
    }
}

impl Ln {
    pub fn run(&self, x: &[f32], m: usize, out: &mut [f32]) {
        let d = self.g.len();
        norm_rows(x, m, d, out);
        for row in out[..m * d].chunks_mut(d) {
            for ((o, g), b) in row.iter_mut().zip(&self.g).zip(&self.b) {
                *o = *o * g + b;
            }
        }
    }

    pub fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * self.g.len()];
        self.run(x, m, &mut out);
        out
    }
}

pub(crate) fn silu(x: &mut [f32]) {
    silu_inplace(x);
}

/// `erf(x)` for f32 by the rational approximation of Eigen / XLA (odd numerator over even denominator in `x^2`, input
/// clamped to [-4, 4]): accurate to about 1e-7 and, unlike `libm`'s `erff`, free of branches, so the loops over it
/// vectorise.
#[inline(always)]
#[cfg_attr(
    all(target_arch = "wasm32", target_feature = "simd128"),
    allow(dead_code)
)]
pub(crate) fn erf_f32(x: f32) -> f32 {
    const A: [f32; 5] = [
        0.000_229_050_658_613_506_46,
        0.003_408_291_010_710_950_6,
        0.050_955_695_062_380_86,
        0.185_208_322_399_761_45,
        1.128_379_143_519_084,
    ];
    const B: [f32; 7] = [
        -1.179_160_295_436_169_7e-7,
        0.000_023_547_966_471_313_185,
        0.001_017_962_527_891_488_5,
        0.014_070_470_171_167_667,
        0.110_985_051_782_853_62,
        0.497_469_251_100_675_4,
        1.0,
    ];
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let p = (((A[0] * x2 + A[1]) * x2 + A[2]) * x2 + A[3]) * x2 + A[4];
    let q = (((((B[0] * x2 + B[1]) * x2 + B[2]) * x2 + B[3]) * x2 + B[4]) * x2 + B[5]) * x2 + B[6];
    x * p / q
}

/// Exact (erf) GELU in place.
pub(crate) fn gelu(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        gelu_inplace(x);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + erf_f32(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

/// `1 / (1 + exp(-x))` in place.
pub(crate) fn sigmoid(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = -*v;
    }
    exp_inplace(x);
    for v in x.iter_mut() {
        *v = 1.0 / (1.0 + *v);
    }
}

/// In-place softmax of `x` (one row).
pub(crate) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v -= max;
    }
    exp_inplace(x);
    let sum: f32 = x.iter().sum();
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Attention of one query token over `len` cached tokens.
///
/// `q[heads * dh]`, `k` / `v` rows of `heads * dh` (row stride `stride`, `len` rows), `bias(h, j)` the additive logit bias
/// (`None`: no bias). The output is written to `o[heads * dh]`. `scores` is scratch of at least `len` floats.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_one(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    stride: usize,
    len: usize,
    heads: usize,
    bias: Option<&dyn Fn(usize, usize) -> f32>,
    scores: &mut [f32],
    o: &mut [f32],
) {
    let dh = q.len() / heads;
    let scale = 1.0 / (dh as f32).sqrt();
    for h in 0..heads {
        let qh = &q[h * dh..(h + 1) * dh];
        let sc = &mut scores[..len];
        for (j, s) in sc.iter_mut().enumerate() {
            let kh = &k[j * stride + h * dh..j * stride + (h + 1) * dh];
            let mut dot = 0f32;
            for d in 0..dh {
                dot = fmadd(qh[d], kh[d], dot);
            }
            *s = dot * scale + bias.map_or(0.0, |f| f(h, j));
        }
        softmax(sc);
        let oh = &mut o[h * dh..(h + 1) * dh];
        oh.fill(0.0);
        for (j, p) in sc.iter().enumerate() {
            let vh = &v[j * stride + h * dh..j * stride + (h + 1) * dh];
            for d in 0..dh {
                oh[d] = fmadd(*p, vh[d], oh[d]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_naive_for_any_batch() {
        for (k, n) in [(37usize, 53usize), (4, 16), (5, 8), (64, 7)] {
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
                .collect(); // torch layout [n, k]
            let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
            let lin = Lin::from_torch(&w, bias.clone(), k, n);
            let m = 11;
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 104729) % 97) as f32 / 48.0 - 1.0)
                .collect();
            let mut full = vec![0f32; m * n];
            lin.run(&a, m, &mut full);
            for i in 0..m {
                for j in 0..n {
                    let want: f64 = bias[j] as f64
                        + (0..k)
                            .map(|kk| a[i * k + kk] as f64 * w[j * k + kk] as f64)
                            .sum::<f64>();
                    assert!(
                        (full[i * n + j] as f64 - want).abs() < 1e-4,
                        "{k}x{n} {i} {j}"
                    );
                }
                // one row alone gives the same bits as inside the batch
                let mut one = vec![0f32; n];
                lin.run(&a[i * k..(i + 1) * k], 1, &mut one);
                assert_eq!(&one[..], &full[i * n..(i + 1) * n], "{k}x{n} row {i}");
            }
        }
    }

    #[test]
    fn fast_erf_is_accurate() {
        let mut worst = 0f32;
        let mut x = -6.0f32;
        while x < 6.0 {
            worst = worst.max((erf_f32(x) - candle_core::cpu::erf::erf_f32(x)).abs());
            x += 0.0007;
        }
        assert!(worst < 1e-6, "erf approximation error {worst}");
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [0.5f32, -1.0, 3.0, f32::NEG_INFINITY];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(x[3], 0.0);
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    #[test]
    #[ignore = "timing"]
    fn gemm_speed() {
        for (m, k, n) in [
            (16usize, 384usize, 1536usize),
            (16, 1536, 384),
            (16, 384, 768),
            (64, 384, 1536),
            (4, 384, 1536),
            (1, 384, 1536),
        ] {
            let w: Vec<f32> = (0..k * n)
                .map(|i| ((i * 7919) % 101) as f32 / 500.0 - 0.1)
                .collect();
            let lin = Lin::from_torch(&w, vec![0.0; n], k, n);
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 104729) % 97) as f32 / 480.0 - 0.1)
                .collect();
            let mut out = vec![0f32; m * n];
            let reps = 50;
            lin.run(&a, m, &mut out);
            let t = std::time::Instant::now();
            for _ in 0..reps {
                lin.run(&a, m, &mut out);
            }
            let s = t.elapsed().as_secs_f64() / reps as f64;
            println!(
                "m {m:3} k {k:5} n {n:5}: {:.1} us, {:.1} GFLOP/s",
                s * 1e6,
                2.0 * (m * k * n) as f64 / s / 1e9
            );
            std::hint::black_box(&out);
        }
    }
}

#[cfg(test)]
mod bench2 {
    use super::*;

    #[test]
    #[ignore = "timing"]
    fn activation_speed() {
        let n = 16 * 1536;
        let base: Vec<f32> = (0..n)
            .map(|i| ((i * 7919) % 1000) as f32 / 100.0 - 5.0)
            .collect();
        let time = |name: &str, f: &dyn Fn(&mut [f32])| {
            let mut x = base.clone();
            f(&mut x);
            let t = std::time::Instant::now();
            for _ in 0..50 {
                x.copy_from_slice(&base);
                f(&mut x);
            }
            println!(
                "{name}: {:.1} us per {n} ({:.2} ns/elem)",
                t.elapsed().as_secs_f64() / 50.0 * 1e6,
                t.elapsed().as_secs_f64() / 50.0 / n as f64 * 1e9
            );
        };
        time("gelu", &|x| gelu(x));
        time("silu", &|x| silu(x));
        time("sigmoid", &|x| sigmoid(x));
        time("copy", &|_| {});
        let mut o = vec![0f32; 16 * 384];
        let t = std::time::Instant::now();
        for _ in 0..200 {
            norm_rows(&base[..16 * 384], 16, 384, &mut o);
        }
        println!(
            "norm_rows 16x384: {:.1} us",
            t.elapsed().as_secs_f64() / 200.0 * 1e6
        );
    }
}
