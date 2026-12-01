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

#[cfg(test)]
mod tests {
    use super::*;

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
