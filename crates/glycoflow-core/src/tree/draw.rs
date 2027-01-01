//! Draws from the mixture densities of a slot: a von Mises mixture for a torsion, a Gaussian mixture for a bridge angle
//! or a pucker component (`tree.mixture_sample`), on the crate's own generator.

use crate::rng::SplitMix64;

/// An independent stream for conformer `index` of the ensemble seeded with `seed` (splitmix finalisers on both, so
/// neighbouring conformers do not share a shifted copy of one stream).
pub fn conformer_stream(seed: u64, index: u64) -> SplitMix64 {
    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    let base = mix(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    SplitMix64::new(mix(
        base ^ mix(index.wrapping_add(1).wrapping_mul(0xD6E8_FEB8_6659_FD93))
    ))
}

/// Softmax of `logits` in f64.
fn weights(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut w: Vec<f64> = logits.iter().map(|&l| (l as f64 - max).exp()).collect();
    let s: f64 = w.iter().sum();
    for v in w.iter_mut() {
        *v /= s;
    }
    w
}

/// Standard normal draw (Box-Muller, one value per call).
pub fn normal(rng: &mut SplitMix64) -> f64 {
    let u = rng.uniform_f64().max(1e-300);
    let v = rng.uniform_f64();
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

/// A draw from von Mises(0, kappa) by Best & Fisher's rejection sampler.
pub fn von_mises_zero(kappa: f64, rng: &mut SplitMix64) -> f64 {
    use std::f64::consts::PI;
    if kappa < 1e-6 {
        return (rng.uniform_f64() * 2.0 - 1.0) * PI;
    }
    let tau = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
    let rho = (tau - (2.0 * tau).sqrt()) / (2.0 * kappa);
    let r = (1.0 + rho * rho) / (2.0 * rho);
    loop {
        let u1 = rng.uniform_f64();
        let u2 = rng.uniform_f64().max(1e-300);
        let u3 = rng.uniform_f64();
        let z = (PI * u1).cos();
        let f = (1.0 + r * z) / (r + z);
        let c = kappa * (r - f);
        if c * (2.0 - c) - u2 > 0.0 || (c / u2).ln() + 1.0 - c >= 0.0 {
            let theta = f.clamp(-1.0, 1.0).acos();
            return if u3 > 0.5 { theta } else { -theta };
        }
    }
}

/// Wrap radians to [-pi, pi).
fn wrap(a: f64) -> f64 {
    use std::f64::consts::PI;
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// One draw of a torsion from the circular head `logits[4M]` = (log weights, sin, cos, log kappa).
pub fn draw_circ(logits: &[f32], m: usize, kappa_clamp: [f32; 2], rng: &mut SplitMix64) -> f32 {
    let w = weights(&logits[..m]);
    let k = rng.categorical(&w);
    let mu = logits[m + k].atan2(logits[2 * m + k]) as f64;
    let kappa = (logits[3 * m + k].clamp(kappa_clamp[0], kappa_clamp[1]) as f64).exp();
    wrap(mu + von_mises_zero(kappa, rng)) as f32
}

/// One draw of an angle or pucker component from the real head `logits[3M]` = (log weights, mean, log scale).
pub fn draw_real(logits: &[f32], m: usize, scale_clamp: [f32; 2], rng: &mut SplitMix64) -> f32 {
    let w = weights(&logits[..m]);
    let k = rng.categorical(&w);
    let mu = logits[m + k];
    let s = logits[2 * m + k]
        .clamp(scale_clamp[0], scale_clamp[1])
        .exp();
    mu + s * normal(rng) as f32
}

/// `log(exp(-x) I0(x))` for `x >= 0` (`torch.special.i0e(x).log()`): the power series up to 30, the asymptotic expansion beyond.
pub fn log_i0e(x: f64) -> f64 {
    if x <= 30.0 {
        // I0(x) = sum_k (x^2 / 4)^k / (k!)^2
        let q = x * x / 4.0;
        let (mut term, mut sum) = (1.0f64, 1.0f64);
        for k in 1..200 {
            term *= q / ((k * k) as f64);
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        sum.ln() - x
    } else {
        // exp(-x) I0(x) ~ 1 / sqrt(2 pi x) * sum_k ((2k-1)!!)^2 / (k! (8x)^k)
        let (mut term, mut sum) = (1.0f64, 1.0f64);
        for k in 1..8 {
            let odd = (2 * k - 1) as f64;
            term *= odd * odd / (k as f64 * 8.0 * x);
            sum += term;
        }
        sum.ln() - 0.5 * (2.0 * std::f64::consts::PI * x).ln()
    }
}

/// `log softmax` of the mixture logits in f64, computed from the shifted logits (a large common offset does not cancel the result).
fn log_softmax_weights(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    let lse = sum.ln();
    logits.iter().map(|&l| (l as f64 - max) - lse).collect()
}

/// `log sum exp` of terms (-inf when every term is -inf).
fn logsumexp(v: &[f64]) -> f64 {
    if v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    max + v.iter().map(|&x| (x - max).exp()).sum::<f64>().ln()
}

/// Negative log density of the torsion `v` (radians) under the von Mises mixture `logits[4M]` = (log weights, sin, cos,
/// log kappa) (`tree.mixture_nll`, circular head): flat measure in radians.
pub fn nll_circ(logits: &[f32], m: usize, kappa_clamp: [f32; 2], v: f32) -> f64 {
    let lw = log_softmax_weights(&logits[..m]);
    let terms: Vec<f64> = (0..m)
        .map(|k| {
            let mu = logits[m + k].atan2(logits[2 * m + k]) as f64;
            let kappa = (logits[3 * m + k].clamp(kappa_clamp[0], kappa_clamp[1]) as f64).exp();
            lw[k] + kappa * ((v as f64 - mu).cos() - 1.0)
                - (2.0 * std::f64::consts::PI).ln()
                - log_i0e(kappa)
        })
        .collect();
    -logsumexp(&terms)
}

/// Negative log density of the angle or pucker component `v` (standard units) under the Gaussian mixture `logits[3M]` =
/// (log weights, mean, log scale) (`tree.mixture_nll`, real head).
pub fn nll_real(logits: &[f32], m: usize, scale_clamp: [f32; 2], v: f32) -> f64 {
    let lw = log_softmax_weights(&logits[..m]);
    let terms: Vec<f64> = (0..m)
        .map(|k| {
            let mu = logits[m + k] as f64;
            let ls = logits[2 * m + k].clamp(scale_clamp[0], scale_clamp[1]) as f64;
            let z = (v as f64 - mu) / ls.exp();
            lw[k] - 0.5 * z * z - ls - 0.5 * (2.0 * std::f64::consts::PI).ln()
        })
        .collect();
    -logsumexp(&terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_i0e_matches_torch() {
        // torch.special.i0e(x).log() in float64
        for (x, want) in [
            (0.0f64, 0.0f64),
            (1.0, -0.7640856414928213),
            (10.0, -2.0570279168813044),
            (30.0, -2.615298566828064),
            (50.0, -2.8724244981281957),
            (300.0, -3.7704124069977714),
            (1808.0, -4.668857647381775),
        ] {
            assert!(
                (log_i0e(x) - want).abs() < 1e-11,
                "{x}: {} vs {want}",
                log_i0e(x)
            );
        }
        // continuity at the switch between the series and the asymptotic expansion
        assert!((log_i0e(30.0) - log_i0e(30.0 + 1e-7)).abs() < 2e-8);
    }

    #[test]
    fn the_normalisation_survives_a_large_common_offset() {
        // two equal weights: the log weights are -ln 2 whatever the logits' common offset
        let at = |off: f32| nll_real(&[off, off, 0.0, 0.0, 0.0, 0.0], 2, [-6.0, 3.0], 0.0);
        let want = at(0.0);
        // two identical standard normals at their mean: the density is 1 / sqrt(2 pi)
        assert!(
            (want - 0.5 * (2.0 * std::f64::consts::PI).ln()).abs() < 1e-12,
            "{want}"
        );
        for off in [1e10f32, 1e20, -1e10] {
            assert!(
                (at(off) - want).abs() < 1e-12,
                "{off}: {} vs {want}",
                at(off)
            );
        }
        assert_eq!(
            logsumexp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn mixture_densities_integrate_to_one() {
        // a two-component von Mises mixture and a two-component Gaussian mixture
        let m = 2;
        let circ: Vec<f32> = vec![0.3, -0.2, 0.0, 1.0, 1.0, -1.0, 2.0, 5.0];
        let n = 20_000;
        let tau = 2.0 * std::f64::consts::PI;
        let mut s = 0.0;
        for i in 0..n {
            let v = (-std::f64::consts::PI + tau * (i as f64 + 0.5) / n as f64) as f32;
            s += (-nll_circ(&circ, m, [-3.0, 7.5], v)).exp() * tau / n as f64;
        }
        assert!(
            (s - 1.0).abs() < 1e-4,
            "von Mises mixture integrates to {s}"
        );
        let real: Vec<f32> = vec![0.2, -0.4, -1.0, 2.0, -0.5, -1.0];
        let (mut s, h) = (0.0, 1e-3);
        let mut v = -12.0f64;
        while v < 12.0 {
            s += (-nll_real(&real, m, [-6.0, 3.0], v as f32)).exp() * h;
            v += h;
        }
        assert!((s - 1.0).abs() < 1e-3, "gaussian mixture integrates to {s}");
    }

    #[test]
    fn von_mises_moments() {
        let mut rng = conformer_stream(1, 0);
        for kappa in [0.05f64, 1.0, 20.0, 1800.0] {
            let n = 40_000;
            let (mut c, mut s) = (0.0, 0.0);
            for _ in 0..n {
                let x = von_mises_zero(kappa, &mut rng);
                c += x.cos();
                s += x.sin();
            }
            // E cos = I1(k)/I0(k): the series for small kappa, the asymptotic expansion for large
            let want = if kappa < 50.0 {
                let (mut i0, mut i1, mut t0, mut t1) = (0.0f64, 0.0f64, 1.0f64, kappa / 2.0);
                for j in 0..400 {
                    i0 += t0;
                    i1 += t1;
                    t0 *= (kappa / 2.0).powi(2) / ((j + 1) as f64).powi(2);
                    t1 *= (kappa / 2.0).powi(2) / ((j + 1) as f64 * (j + 2) as f64);
                }
                i1 / i0
            } else {
                1.0 - 1.0 / (2.0 * kappa) - 1.0 / (8.0 * kappa * kappa)
            };
            let tol = 4.0 * (0.5 / n as f64).sqrt();
            assert!(
                (c / n as f64 - want).abs() < tol.max(2e-3),
                "kappa {kappa}: {} vs {want}",
                c / n as f64
            );
            assert!((s / n as f64).abs() < tol.max(2e-3));
        }
    }

    #[test]
    fn streams_are_independent_of_each_other() {
        let a: Vec<u64> = (0..4).map(|_| 0).collect();
        let _ = a;
        let mut s0 = conformer_stream(5, 0);
        let mut s1 = conformer_stream(5, 1);
        let x0: Vec<u64> = (0..16).map(|_| s0.next_u64()).collect();
        let x1: Vec<u64> = (0..16).map(|_| s1.next_u64()).collect();
        assert!(x0.iter().all(|v| !x1.contains(v)));
    }
}
