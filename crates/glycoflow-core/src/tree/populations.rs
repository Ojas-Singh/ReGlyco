//! Populations of GlycoFlow-Tree: what fraction of the model's draws sits in each state of each glycosidic linkage and in each
//! global-shape basin (`glycoflow/tree/basins.py`, the v13 probability study).
//!
//! A *probability* of a conformer is not a useful quantity (log q is a density over internal coordinates under one placement
//! order); the quantity that agrees with "sample a lot and count" is the mass `P(B) = Pr[draw in B]` of a basin `B`. Two kinds of
//! basin are defined:
//!
//! * a **linkage state**: the tuple of Voronoi cells of the linkage torsions (phi, psi, omega of a 1-6 link) of one glycosidic
//!   linkage, the centres being the peaks of the smoothed torsion histogram holding at least 3 % of the draws;
//! * a **shape basin**: k-means (k = min(5, sugars)) of the draws on all ring-centroid distances.
//!
//! The mass of a linkage state is estimated by **nested Rao-Blackwellisation**: for every draw the linkage's own slots are re-drawn
//! `m` times from the model given everything the draw placed before them, and the last multi-cell torsion enters by the exact
//! mass of its cells under the mixture at that point. The estimate is unbiased and has about a twelfth of the variance of counting at
//! the same number of draws (the study: 512 draws reach the pass share counting reaches with 2,048). Shape basins have no cheaper
//! estimator: they are counted.
//!
//! Populations are those of the *raw* draws of the sampler (before the relaxation, on the template and flanking-angle table the
//! sampler used); the basin of each relaxed conformer is reported next to them. They are properties of the sampler with its template,
//! not Boltzmann weights, and they are over-confident or wrong at linkages the model has not seen (the support flag).

use super::draw::conformer_stream;
use super::flank::{link_support, Support};
use super::place::slot_chain;
use super::{TreeEnsemble, TreeGlycan, TreeModel};
use crate::error::{Error, Result};
use crate::geometry::P3;
use crate::rng::SplitMix64;

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
const PI: f64 = std::f64::consts::PI;
/// kcal/mol at 298.15 K
pub const KT_KCAL: f64 = 0.001_987_204 * 298.15;
/// Fraction of the draws a torsion cell must hold to be a cell of a linkage state.
pub const MIN_CELL_FRACTION: f64 = 0.03;

/// Angle wrapped to (-pi, pi].
fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// Sorted basin centres (radians) of one torsion from its values: peaks of the smoothed circular histogram (72 bins), each the circular
/// mean of its members (nearest-centre assignment), keeping the cells that hold at least `minfrac` of the values after the recentring
/// (`basins.torsion_centres`). One centre at least.
pub fn torsion_centres(values: &[f64], bins: usize, minfrac: f64) -> Vec<f64> {
    let t: Vec<f64> = values
        .iter()
        .map(|&v| {
            let w = wrap(v);
            if w >= PI {
                w - TWO_PI
            } else {
                w
            }
        })
        .collect();
    let mut h = vec![0f64; bins];
    for &v in &t {
        let i = (((v + PI) / TWO_PI * bins as f64).floor() as isize).clamp(0, bins as isize - 1)
            as usize;
        h[i] += 1.0;
    }
    // Gaussian kernel of sigma 2 bins over +-6, normalised; the histogram wrapped around the circle
    let mut kern: Vec<f64> = (-6..=6)
        .map(|i| (-0.5 * (i as f64 / 2.0).powi(2)).exp())
        .collect();
    let ks: f64 = kern.iter().sum();
    kern.iter_mut().for_each(|k| *k /= ks);
    let s: Vec<f64> = (0..bins)
        .map(|i| {
            (-6..=6isize)
                .map(|d| {
                    h[(i as isize + d).rem_euclid(bins as isize) as usize] * kern[(d + 6) as usize]
                })
                .sum()
        })
        .collect();
    let mut pk: Vec<usize> = (0..bins)
        .filter(|&i| s[i] >= s[(i + bins - 1) % bins] && s[i] > s[(i + 1) % bins])
        .collect();
    if pk.is_empty() {
        let mut best = 0;
        for i in 0..bins {
            if h[i] > h[best] {
                best = i;
            }
        }
        pk.push(best);
    }
    let mut c: Vec<f64> = pk
        .iter()
        .map(|&i| (i as f64 + 0.5) * TWO_PI / bins as f64 - PI)
        .collect();
    for _ in 0..=c.len() {
        let lab: Vec<usize> = t.iter().map(|&v| nearest(v, &c)).collect();
        let frac: Vec<f64> = (0..c.len())
            .map(|j| lab.iter().filter(|&&l| l == j).count() as f64 / t.len() as f64)
            .collect();
        let moved: Vec<f64> = (0..c.len())
            .map(|j| {
                let (mut sn, mut cs, mut any) = (0.0, 0.0, false);
                for (&v, &l) in t.iter().zip(&lab) {
                    if l == j {
                        sn += v.sin();
                        cs += v.cos();
                        any = true;
                    }
                }
                if any {
                    sn.atan2(cs)
                } else {
                    c[j]
                }
            })
            .collect();
        c = moved;
        let small = frac.iter().any(|&f| f < minfrac);
        if c.len() == 1 || !small {
            break;
        }
        let mut worst = 0;
        for j in 0..frac.len() {
            if frac[j] < frac[worst] {
                worst = j;
            }
        }
        c.remove(worst);
    }
    let mut out: Vec<f64> = c.iter().map(|&v| wrap(v)).collect();
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if out.len() > 1 {
        let mut keep = vec![out[0]];
        for w in out.windows(2) {
            if wrap(w[1] - w[0]).abs() > 1e-6 {
                keep.push(w[1]);
            }
        }
        out = keep;
    }
    if out.len() > 1 && wrap(out[0] - out[out.len() - 1]).abs() <= 1e-6 {
        out.pop();
    }
    out
}

/// Index of the centre nearest to `v` on the circle (the first of equals).
pub fn nearest(v: f64, centres: &[f64]) -> usize {
    let mut best = (0, f64::INFINITY);
    for (j, &c) in centres.iter().enumerate() {
        let d = wrap(v - c).abs();
        if d < best.1 {
            best = (j, d);
        }
    }
    best.0
}

/// Arc (lo, hi) in radians of the Voronoi cell of every (sorted) centre; a single centre owns the whole circle.
pub fn cell_arcs(centres: &[f64]) -> Vec<(f64, f64)> {
    let k = centres.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![(-PI, PI)];
    }
    let mut cc = centres.to_vec();
    cc.push(centres[0] + TWO_PI);
    let mid: Vec<f64> = (0..k).map(|i| (cc[i] + cc[i + 1]) / 2.0).collect();
    (0..k)
        .map(|i| {
            (
                if i > 0 {
                    mid[i - 1]
                } else {
                    mid[k - 1] - TWO_PI
                },
                mid[i],
            )
        })
        .collect()
}

/// Gauss-Legendre nodes and weights on [-1, 1].
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0f64; n], vec![0f64; n]);
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut pp = 1.0;
        for _ in 0..100 {
            let (mut p1, mut p2) = (1.0f64, 0.0f64);
            for j in 0..n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j + 1) as f64 * z * p2 - j as f64 * p3) / (j + 1) as f64;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / pp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x[n - 1 - i] = z;
        w[n - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
    (x, w)
}

/// Probability of the arc `[lo, hi]` (radians, `hi - lo <= 2 pi`) under the von Mises mixture whose circular head is `logits[4M]`:
/// Gauss-Legendre quadrature of each component over the part of the arc within 14 widths of its mean (`basins.vm_mixture_arc_mass`;
/// absolute accuracy better than 1e-4).
pub fn vm_mixture_arc_mass(
    logits: &[f32],
    m: usize,
    kappa_clamp: [f32; 2],
    lo: f64,
    hi: f64,
    gl: &(Vec<f64>, Vec<f64>),
) -> f64 {
    vm_mixture_arc_masses(logits, m, kappa_clamp, &[(lo, hi)], gl)[0]
}

/// [`vm_mixture_arc_mass`] of several arcs under one mixture: the weights, centres and normalisations of the components are computed
/// once. A component whose weight is below 1e-12 is left out (its mass cannot reach the accuracy of the quadrature).
pub fn vm_mixture_arc_masses(
    logits: &[f32],
    m: usize,
    kappa_clamp: [f32; 2],
    arcs: &[(f64, f64)],
    gl: &(Vec<f64>, Vec<f64>),
) -> Vec<f64> {
    let max = logits[..m]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits[..m].iter().map(|&l| (l as f64 - max).exp()).sum();
    if !(max.is_finite() && sum.is_finite() && sum > 0.0)
        || logits[m..4 * m].iter().any(|v| !v.is_finite())
    {
        return vec![f64::NAN; arcs.len()];
    }
    // (weight, mean, kappa, log of the density's normalisation) per component
    let comps: Vec<(f64, f64, f64, f64)> = (0..m)
        .filter_map(|k| {
            let w = ((logits[k] as f64 - max) - sum.ln()).exp();
            if w < 1e-12 {
                return None;
            }
            let mu = logits[m + k].atan2(logits[2 * m + k]) as f64;
            let kappa = (logits[3 * m + k].clamp(kappa_clamp[0], kappa_clamp[1]) as f64).exp();
            Some((w, mu, kappa, -TWO_PI.ln() - super::draw::log_i0e(kappa)))
        })
        .collect();
    arcs.iter()
        .map(|&(lo, hi)| {
            if hi - lo >= TWO_PI - 1e-9 {
                return 1.0;
            }
            let mut mass = 0.0;
            for &(w, mu, kappa, lognorm) in &comps {
                let a = (lo - mu + PI).rem_euclid(TWO_PI) - PI;
                let b = a + (hi - lo);
                let reach = PI.min(14.0 / kappa.sqrt());
                let mut total = 0.0;
                for (lo_p, hi_p) in [(a, b.min(PI)), (-PI, b - TWO_PI)] {
                    let (l, h) = (lo_p.max(-reach), hi_p.min(reach));
                    if h > l {
                        let (half, mid) = ((h - l) / 2.0, (h + l) / 2.0);
                        let mut piece = 0.0;
                        for (&xg, &wg) in gl.0.iter().zip(&gl.1) {
                            piece += wg * (kappa * ((mid + half * xg).cos() - 1.0) + lognorm).exp();
                        }
                        total += piece * half;
                    }
                }
                mass += w * total;
            }
            mass.clamp(0.0, 1.0)
        })
        .collect()
}

/// Jeffreys interval of a binomial proportion: the central `level` quantiles of Beta(count + 1/2, n - count + 1/2) by bisection on the
/// regularised incomplete beta function (`basins.jeffreys_interval`); 0 below when count = 0, 1 above when count = n.
pub fn jeffreys_interval(count: f64, n: f64, level: f64) -> (f64, f64) {
    let (a, b) = (count + 0.5, n - count + 0.5);
    let lgamma = |x: f64| ln_gamma(x);
    let ibeta = |x: f64| -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        let lbeta = lgamma(a + b) - lgamma(a) - lgamma(b);
        let front = (lbeta + a * x.ln() + b * (1.0 - x).ln()).exp();
        let cf = |xx: f64, aa: f64, bb: f64| -> f64 {
            let (qab, qap, qam) = (aa + bb, aa + 1.0, aa - 1.0);
            let fix = |v: f64| if v.abs() > 1e-30 { v } else { 1e-30 };
            let (mut c, mut d) = (1.0, 1.0 - qab * xx / qap);
            d = 1.0 / fix(d);
            let mut h = d;
            for mm in 1..300 {
                let m2 = (2 * mm) as f64;
                let mm = mm as f64;
                let aam = mm * (bb - mm) * xx / ((qam + m2) * (aa + m2));
                d = 1.0 / fix(1.0 + aam * d);
                c = fix(1.0 + aam / c);
                h *= d * c;
                let aam = -(aa + mm) * (qab + mm) * xx / ((aa + m2) * (qap + m2));
                d = 1.0 / fix(1.0 + aam * d);
                c = fix(1.0 + aam / c);
                let de = d * c;
                h *= de;
                if (de - 1.0).abs() < 1e-12 {
                    break;
                }
            }
            h
        };
        if x < (a + 1.0) / (a + b + 2.0) {
            front * cf(x, a, b) / a
        } else {
            1.0 - front * cf(1.0 - x, b, a) / b
        }
    };
    let quantile = |p: f64| -> f64 {
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        for _ in 0..60 {
            let mid = (lo + hi) / 2.0;
            if ibeta(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (lo + hi) / 2.0
    };
    let al = (1.0 - level) / 2.0;
    (
        if count == 0.0 { 0.0 } else { quantile(al) },
        if count == n { 1.0 } else { quantile(1.0 - al) },
    )
}

/// ln Gamma(x) (Lanczos, g = 7), x > 0.
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (PI / (PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, &c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * TWO_PI.ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// -kT ln(p_a / p_b) in kcal/mol (298.15 K): +inf when only `p_a` is zero, -inf when only `p_b` is zero, NaN when both are.
pub fn free_energy_kcal(p_a: f64, p_b: f64) -> f64 {
    if p_a <= 0.0 && p_b <= 0.0 {
        f64::NAN
    } else if p_a <= 0.0 {
        f64::INFINITY
    } else if p_b <= 0.0 {
        f64::NEG_INFINITY
    } else {
        -KT_KCAL * (p_a / p_b).ln()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the partition into linkage states
// ---------------------------------------------------------------------------------------------------------------------

/// States of the glycosidic linkages: `sugars[l]` is the child sugar of linkage `l`, `slots[l]` its linkage torsion slots and
/// `centres[l][j]` the sorted basin centres (radians) of torsion `j`. The code of a draw's state is the mixed-radix number of its cells.
#[derive(Clone, Debug)]
pub struct LinkagePartition {
    pub sugars: Vec<usize>,
    pub slots: Vec<Vec<usize>>,
    pub centres: Vec<Vec<Vec<f64>>>,
}

impl LinkagePartition {
    /// The linkage torsion slots of every sugar except the root (slot type 1).
    fn link_slots(g: &TreeGlycan) -> Vec<(usize, Vec<usize>)> {
        let t = &g.tables;
        (0..t.n_sugars)
            .filter(|&s| t.parent[s] != s)
            .filter_map(|s| {
                let v: Vec<usize> = (0..t.n_slots)
                    .filter(|&j| t.slot_type[s * t.n_slots + j] == 1)
                    .collect();
                (!v.is_empty()).then_some((s, v))
            })
            .collect()
    }

    /// The partition of draws `vals` `[n, R, V]` (basin centres from the draws themselves, torsion cells of at least `MIN_CELL_FRACTION`).
    pub fn from_values(g: &TreeGlycan, vals: &[f32]) -> Self {
        let t = &g.tables;
        let (r, nv) = (t.n_sugars, t.n_slots);
        let n = vals.len() / (r * nv);
        let ls = Self::link_slots(g);
        let centres = ls
            .iter()
            .map(|(s, vs)| {
                vs.iter()
                    .map(|&v| {
                        let col: Vec<f64> =
                            (0..n).map(|i| vals[(i * r + s) * nv + v] as f64).collect();
                        torsion_centres(&col, 72, MIN_CELL_FRACTION)
                    })
                    .collect()
            })
            .collect();
        Self {
            sugars: ls.iter().map(|(s, _)| *s).collect(),
            slots: ls.into_iter().map(|(_, v)| v).collect(),
            centres,
        }
    }

    /// Fails unless the partition fits the glycan (its sugars and slots are the glycan's linkage torsion slots, in order; the centres
    /// of every torsion are finite, sorted, distinct and within [-pi, pi)).
    pub fn validate(&self, g: &TreeGlycan) -> Result<()> {
        let want = Self::link_slots(g);
        let bad = |m: &str| Err(Error::Invalid(format!("linkage partition: {m}")));
        if self.sugars.len() != want.len()
            || self.slots.len() != want.len()
            || self.centres.len() != want.len()
        {
            return bad("it does not belong to this glycan (linkage sugars differ)");
        }
        for (l, (s, vs)) in want.iter().enumerate() {
            if self.sugars[l] != *s || &self.slots[l] != vs || self.centres[l].len() != vs.len() {
                return bad("it does not belong to this glycan (linkage torsion slots differ)");
            }
            for c in &self.centres[l] {
                let ok = !c.is_empty()
                    && c.iter()
                        .all(|v| v.is_finite() && *v >= -PI - 1e-9 && *v < PI - 1e-9)
                    && c.windows(2).all(|w| w[1] - w[0] > 1e-9)
                    && c[c.len() - 1] - c[0] < TWO_PI - 1e-9;
                if !ok {
                    return bad("centres must be finite, sorted, distinct and within [-pi, pi)");
                }
            }
        }
        Ok(())
    }

    /// Cells per torsion of every linkage.
    pub fn radix(&self) -> Vec<Vec<usize>> {
        self.centres
            .iter()
            .map(|cs| cs.iter().map(Vec::len).collect())
            .collect()
    }

    /// Number of states of every linkage.
    pub fn n_states(&self) -> Vec<usize> {
        self.radix().iter().map(|r| r.iter().product()).collect()
    }

    /// State code of every draw and linkage `[n][L]`.
    pub fn states(&self, g: &TreeGlycan, vals: &[f32]) -> Vec<Vec<usize>> {
        let t = &g.tables;
        let (r, nv) = (t.n_sugars, t.n_slots);
        let n = vals.len() / (r * nv);
        (0..n)
            .map(|i| {
                (0..self.sugars.len())
                    .map(|l| {
                        let mut code = 0;
                        for (j, &v) in self.slots[l].iter().enumerate() {
                            let cell = nearest(
                                vals[(i * r + self.sugars[l]) * nv + v] as f64,
                                &self.centres[l][j],
                            );
                            code = code * self.centres[l][j].len() + cell;
                        }
                        code
                    })
                    .collect()
            })
            .collect()
    }

    /// Cells of the torsions of linkage `l` for a state code.
    pub fn decode(&self, l: usize, mut code: usize) -> Vec<usize> {
        let mut cells = Vec::new();
        for c in self.centres[l].iter().rev() {
            let k = c.len();
            cells.push(code % k);
            code /= k;
        }
        cells.reverse();
        cells
    }

    /// Centre (degrees) of the cell of every torsion of linkage `l` for a state code.
    pub fn state_angles_deg(&self, l: usize, code: usize) -> Vec<f64> {
        self.decode(l, code)
            .iter()
            .enumerate()
            .map(|(j, &c)| self.centres[l][j][c].to_degrees())
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// shape basins
// ---------------------------------------------------------------------------------------------------------------------

fn d2(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn argmin_centre(x: &[f64], centres: &[Vec<f64>]) -> usize {
    let mut best = (0, f64::INFINITY);
    for (j, c) in centres.iter().enumerate() {
        let d = d2(x, c);
        if d < best.1 {
            best = (j, d);
        }
    }
    best.0
}

/// k-means with k-means++ seeding (`basins.kmeans`; the random numbers are the crate's, not numpy's): centres `[k][D]` and labels.
fn kmeans(x: &[Vec<f64>], k: usize, iters: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut rng = SplitMix64::new(seed);
    let n = x.len();
    let mut cen = vec![x[(rng.uniform_f64() * n as f64) as usize % n].clone()];
    for _ in 1..k {
        let d: Vec<f64> = x
            .iter()
            .map(|p| cen.iter().map(|c| d2(p, c)).fold(f64::INFINITY, f64::min))
            .collect();
        let tot: f64 = d.iter().sum();
        let pick = if tot > 0.0 {
            rng.categorical(&d)
        } else {
            (rng.uniform_f64() * n as f64) as usize % n
        };
        cen.push(x[pick].clone());
    }
    for _ in 0..iters {
        let lab: Vec<usize> = x.iter().map(|p| argmin_centre(p, &cen)).collect();
        let dim = x[0].len();
        let new: Vec<Vec<f64>> = (0..k)
            .map(|j| {
                let members: Vec<&Vec<f64>> = x
                    .iter()
                    .zip(&lab)
                    .filter(|(_, &l)| l == j)
                    .map(|(p, _)| p)
                    .collect();
                if members.is_empty() {
                    cen[j].clone()
                } else {
                    (0..dim)
                        .map(|q| members.iter().map(|p| p[q]).sum::<f64>() / members.len() as f64)
                        .collect()
                }
            })
            .collect();
        let done = new.iter().zip(&cen).all(|(a, b)| {
            a.iter()
                .zip(b)
                .all(|(u, v)| (u - v).abs() <= 1e-8 + 1e-5 * v.abs())
        });
        cen = new;
        if done {
            break;
        }
    }
    let lab = x.iter().map(|p| argmin_centre(p, &cen)).collect();
    (cen, lab)
}

/// k-means basins of the global shape (ring-centroid distances); `centres[k][D]`.
#[derive(Clone, Debug)]
pub struct ShapeBasins {
    pub centres: Vec<Vec<f64>>,
}

impl ShapeBasins {
    /// Fit on the features of the draws (an empty cluster, from duplicate seeds, is dropped and the labels renumbered).
    pub fn fit(features: &[Vec<f64>], k: usize, seed: u64) -> (Self, Vec<usize>) {
        if features.is_empty() {
            return (
                Self {
                    centres: Vec::new(),
                },
                Vec::new(),
            );
        }
        let k = k.clamp(1, features.len());
        let (mut cen, mut lab) = kmeans(features, k, 100, seed);
        let mut used: Vec<usize> = lab.clone();
        used.sort_unstable();
        used.dedup();
        if used.len() < cen.len() {
            cen = used.iter().map(|&j| cen[j].clone()).collect();
            lab = features.iter().map(|p| argmin_centre(p, &cen)).collect();
        }
        (Self { centres: cen }, lab)
    }

    pub fn assign(&self, features: &[Vec<f64>]) -> Result<Vec<usize>> {
        if !features.is_empty() && !self.is_valid_for(features[0].len()) {
            return Err(Error::Invalid(
                "shape basins: no centres, or centres of another width than the features".into(),
            ));
        }
        if features.iter().any(|p| {
            p.len() != self.centres.first().map_or(0, Vec::len) || p.iter().any(|v| !v.is_finite())
        }) {
            return Err(Error::Invalid(
                "shape basins: a feature row is not finite or has the wrong width".into(),
            ));
        }
        Ok(features
            .iter()
            .map(|p| argmin_centre(p, &self.centres))
            .collect())
    }

    /// Whether the basins can label `dim`-dimensional features: at least one centre, each of that width and finite.
    pub fn is_valid_for(&self, dim: usize) -> bool {
        !self.centres.is_empty()
            && self
                .centres
                .iter()
                .all(|c| c.len() == dim && c.iter().all(|v| v.is_finite()))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// results
// ---------------------------------------------------------------------------------------------------------------------

/// Populations of the states of one glycosidic linkage (child sugar `child` to its parent `parent`, indices into the model's sugar order).
#[derive(Clone, Debug)]
pub struct LinkagePopulation {
    pub child: usize,
    pub parent: usize,
    /// linkage type, e.g. `DManpa1-6DManp`; `?` if unknown
    pub label: String,
    /// training glycans holding this linkage type (0: unseen; -1: unknown)
    pub support: i64,
    pub flag: Support,
    /// centre of each state's cells in degrees `[K][n_torsions]` (phi, psi[, omega])
    pub angles_deg: Vec<Vec<f64>>,
    /// estimate of the probability of each state under the sampler
    pub p: Vec<f64>,
    /// standard error of `p` (NaN for fewer than 2 draws)
    pub se: Vec<f64>,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    /// fraction of the draws in each state (the plain estimate)
    pub p_counting: Vec<f64>,
    /// `nested-rb(m)`, `rb-last` or `counting`
    pub estimator: String,
}

/// Populations of the global-shape basins of the ensemble. Labels and representatives are properties of the RAW draws.
#[derive(Clone, Debug)]
pub struct ShapePopulation {
    /// basin of every draw
    pub labels: Vec<usize>,
    pub p: Vec<f64>,
    /// Jeffreys 95 % interval
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    /// index of the draw closest to the basin centre (-1 for an empty basin)
    pub medoid: Vec<i64>,
    pub centres: Vec<Vec<f64>>,
    /// -kT ln(p / p_max) in kcal/mol
    pub dg_kcal: Vec<f64>,
    /// basin of the relaxed conformer, when relaxed coordinates were given
    pub labels_relaxed: Option<Vec<usize>>,
    pub frac_changed_by_relaxation: f64,
}

#[derive(Clone, Debug)]
pub struct Populations {
    pub n: usize,
    pub linkages: Vec<LinkagePopulation>,
    pub shape: ShapePopulation,
    /// what not to trust: a sentence per linkage the training set does not cover
    pub flags: Vec<String>,
}

/// How to estimate the populations.
#[derive(Clone, Debug)]
pub struct PopulationOptions {
    /// nested Rao-Blackwell re-draws per draw and linkage (default 8); 0: RB over the last multi-cell torsion only; negative: counting
    pub m: i32,
    /// shape basins: k of the k-means (capped at the number of sugars)
    pub k_shape: usize,
    /// seed of the re-draws (must differ from the seed of the draws) and of the k-means
    pub seed: u64,
    /// draws per batch of the re-draws
    pub batch: usize,
}

impl Default for PopulationOptions {
    fn default() -> Self {
        Self {
            m: 8,
            k_shape: 5,
            seed: 1,
            batch: 128,
        }
    }
}

#[allow(dead_code)]
fn mean_sd(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let sd = if x.len() > 1 {
        (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        f64::NAN
    };
    (m, sd)
}

/// Most states one linkage may have (the product of the cells of its torsions); a partition with more is refused.
pub const MAX_STATES: usize = 1 << 12;

impl TreeModel {
    /// Rao-Blackwellised indicator of every state of every linkage of the draws `vals` `[n, R, V]` (of the sampler of `g`, the sugars
    /// placed in `g.tables.order`): a list over linkages of `[n][n_states]`, whose column mean is an unbiased estimate of the state's
    /// probability under the sampler for a partition that does not depend on `vals`. `m` > 0 re-draws the linkage's slots `m` times given
    /// everything the draw placed before them (nested RB); `m` = 0 uses the draw's own earlier torsions with the exact mass of the last
    /// multi-cell torsion's cells. A linkage with one state has indicator 1. `seed` seeds the re-draws (the result does not depend on how
    /// the draws are batched). This dense form keeps one row per draw and state; [`TreeModel::populations`] accumulates instead.
    pub fn state_masses(
        &self,
        g: &TreeGlycan,
        vals: &[f32],
        part: &LinkagePartition,
        m: usize,
        seed: u64,
    ) -> Result<Vec<Vec<Vec<f64>>>> {
        let n = self.populations_preflight(g, vals, part)?;
        let mut out: Vec<Vec<Vec<f64>>> = part
            .n_states()
            .iter()
            .map(|&k| vec![vec![0f64; k]; n])
            .collect();
        let invalid = self.state_mass_batches(g, vals, part, m, seed, 64, |l, i0, rows| {
            for (i, row) in rows.iter().enumerate() {
                out[l][i0 + i].copy_from_slice(row);
            }
        });
        if invalid > 0 {
            return Err(Error::Invalid(format!(
                "state_masses: {invalid} re-drawn linkage heads had non-finite or empty cell masses (the model's output is not a distribution)"
            )));
        }
        Ok(out)
    }

    /// The checks the population estimators share: whole draws of this glycan, finite, and a partition that fits the glycan with a
    /// bounded number of states per linkage. Returns the number of draws.
    fn populations_preflight(
        &self,
        g: &TreeGlycan,
        vals: &[f32],
        part: &LinkagePartition,
    ) -> Result<usize> {
        let t = &g.tables;
        let row = t.n_sugars * t.n_slots;
        if row == 0 || vals.is_empty() || vals.len() % row != 0 {
            return Err(Error::Invalid(format!(
                "populations: {} values are not whole draws of {} sugars x {} slots",
                vals.len(),
                t.n_sugars,
                t.n_slots
            )));
        }
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("populations: non-finite slot values".into()));
        }
        part.validate(g)?;
        for (l, cs) in part.centres.iter().enumerate() {
            let mut k = 1usize;
            for c in cs {
                k = k
                    .checked_mul(c.len())
                    .filter(|&k| k <= MAX_STATES)
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "populations: linkage {l} has more than {MAX_STATES} states"
                        ))
                    })?;
            }
        }
        Ok(vals.len() / row)
    }

    /// The Rao-Blackwellised state indicators of [`TreeModel::state_masses`], handed batch by batch to `sink(linkage, first draw,
    /// rows)`; returns the number of re-drawn heads whose cell masses were not finite or all zero (counted as zero).
    #[allow(clippy::too_many_arguments)]
    fn state_mass_batches(
        &self,
        g: &TreeGlycan,
        vals: &[f32],
        part: &LinkagePartition,
        m: usize,
        seed: u64,
        batch: usize,
        mut sink: impl FnMut(usize, usize, &[Vec<f64>]),
    ) -> usize {
        let t = &g.tables;
        let (r, nv) = (t.n_sugars, t.n_slots);
        let dh = self.meta.config.slot_dim;
        let n = vals.len() / (r * nv).max(1);
        let mm = self.meta.config.mixtures;
        let consts = &self.meta.constants;
        let gl = gauss_legendre(48);
        let n_states = part.n_states();
        let mut invalid = 0usize;
        if part.sugars.is_empty() || n == 0 {
            return 0;
        }
        let batch = batch.max(1);
        let mut i0 = 0;
        while i0 < n {
            let b = batch.min(n - i0);
            let bvals = &vals[i0 * r * nv..(i0 + b) * r * nv];
            // the decoder context of every sugar of the batch's draws, from one teacher-forced pass in the sampler's order
            let mut ctx = vec![0f32; b * r * dh];
            self.context_pass(g, bvals, &mut ctx);
            for (l, (&s, vs)) in part.sugars.iter().zip(&part.slots).enumerate() {
                let ks: Vec<usize> = part.centres[l].iter().map(Vec::len).collect();
                let multi: Vec<usize> = (0..ks.len()).filter(|&j| ks[j] > 1).collect();
                let mut out = vec![vec![0f64; n_states[l]]; b];
                if multi.is_empty() {
                    out.iter_mut().for_each(|row| row[0] = 1.0);
                    sink(l, i0, &out);
                    continue;
                }
                let last = *multi.last().unwrap();
                let first = if m > 0 { multi[0] } else { last };
                let rep = m.max(1);
                let tail: usize = ks[last + 1..].iter().product();
                let arcs = cell_arcs(&part.centres[l][last]);
                let rows = b * rep;
                let mut cg = vec![0f32; rows * dh];
                let mut given = vec![0f32; rows * nv];
                for i in 0..b {
                    for j in 0..rep {
                        let row = i * rep + j;
                        cg[row * dh..(row + 1) * dh]
                            .copy_from_slice(&ctx[(i * r + s) * dh..(i * r + s + 1) * dh]);
                        given[row * nv..(row + 1) * nv]
                            .copy_from_slice(&bvals[(i * r + s) * nv..(i * r + s + 1) * nv]);
                    }
                }
                // one random stream per re-draw, named by the draw's index in the whole run (not in its batch)
                let mut rngs: Vec<SplitMix64> = (0..rows)
                    .map(|row| {
                        conformer_stream(seed ^ (0xA5A5_0000 + l as u64), ((i0 * rep) + row) as u64)
                    })
                    .collect();
                let (vals_new, logits) = slot_chain(
                    &self.net, g, s, &cg, &given, rows, vs[first], vs[last], &mut rngs,
                );
                for row in 0..rows {
                    let i = row / rep;
                    // the cells of the earlier torsions of the (re-drawn) row, then the exact mass of every cell of the last one
                    let mut code_prev = 0usize;
                    for j in 0..last {
                        code_prev = code_prev * ks[j]
                            + nearest(vals_new[row * nv + vs[j]] as f64, &part.centres[l][j]);
                    }
                    let masses = vm_mixture_arc_masses(
                        &logits[row * 4 * mm..(row + 1) * 4 * mm],
                        mm,
                        consts.kappa_clamp,
                        &arcs,
                        &gl,
                    );
                    let tot: f64 = masses.iter().sum();
                    if !(tot.is_finite() && tot > 0.0) || masses.iter().any(|v| !v.is_finite()) {
                        invalid += 1;
                        continue;
                    }
                    for (k, &ms) in masses.iter().enumerate() {
                        let cell = &mut out[i][(code_prev * ks[last] + k) * tail];
                        *cell = (*cell + ms / tot / rep as f64).min(1.0);
                    }
                }
                sink(l, i0, &out);
            }
            i0 += b;
        }
        invalid
    }

    /// The decoder context (`ctx(g)`, `[n, R, slot_dim]`) of every sugar of the draws `vals`, in the sampler's order and with the geometry
    /// the sampler rebuilt: what a sugar's slots are drawn given.
    fn context_pass(&self, g: &TreeGlycan, vals: &[f32], ctx: &mut [f32]) {
        use super::place::{place, Driver, Geometry};
        let t = &g.tables;
        let (r, nv) = (t.n_sugars, t.n_slots);
        let dh = self.meta.config.slot_dim;
        let n = vals.len() / (r * nv);
        let chunk = 64;
        let mut start = 0;
        while start < n {
            let end = (start + chunk).min(n);
            let mut c = vec![0f32; (end - start) * r * dh];
            place(
                &self.net,
                g,
                &t.order,
                end - start,
                Geometry::Rebuilt,
                Driver::Given(&vals[start * r * nv..end * r * nv]),
                None,
                None,
                None,
                Some(&mut c),
            );
            ctx[start * r * dh..end * r * dh].copy_from_slice(&c);
            start = end;
        }
    }

    /// Ring-centroid distances of the sugars of one conformer (all pairs, A).
    fn ring_distances(g: &TreeGlycan, x: &[P3]) -> Vec<f64> {
        let cen: Vec<[f64; 3]> = g
            .tables
            .rings
            .iter()
            .map(|r| {
                let mut c = [0f64; 3];
                for &a in &r.atoms {
                    for q in 0..3 {
                        c[q] += x[a][q] as f64 / r.atoms.len() as f64;
                    }
                }
                c
            })
            .collect();
        let mut d = Vec::new();
        for i in 0..cen.len() {
            for j in i + 1..cen.len() {
                d.push(((0..3).map(|q| (cen[i][q] - cen[j][q]).powi(2)).sum::<f64>()).sqrt());
            }
        }
        d
    }

    /// Populations of the draws of `ens` (a run of [`TreeModel::sample`] / [`TreeModel::sample_prepared`] of the glycan `g`, starting
    /// at conformer 0 or any slice: the draws are used as given). By default the linkage cells and the shape basins are defined from the
    /// draws themselves, so the intervals are those of data-defined cells; pass `partition` / `shape_basins` fitted on other draws (a
    /// pilot) for the probability of fixed cells. `ens.atoms` must hold the heavy atoms of every conformer for the relaxed labels.
    pub fn populations(
        &self,
        g: &TreeGlycan,
        ens: &TreeEnsemble,
        opts: &PopulationOptions,
        partition: Option<&LinkagePartition>,
        shape_basins: Option<&ShapeBasins>,
    ) -> Result<Populations> {
        let t = &g.tables;
        let (r, nv) = (t.n_sugars, t.n_slots);
        let n = ens.count;
        if n == 0 || ens.values.len() != n * r * nv {
            return Err(Error::Invalid(
                "populations: the draws do not belong to this glycan".into(),
            ));
        }
        let vals = &ens.values;
        let fitted;
        let part = match partition {
            Some(p) => p,
            None => {
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Invalid("populations: non-finite slot values".into()));
                }
                fitted = LinkagePartition::from_values(g, vals);
                &fitted
            }
        };
        self.populations_preflight(g, vals, part)?;
        let states = part.states(g, vals);
        // Rao-Blackwellised estimates: per state the sum and the sum of squares of the draws' masses (a batch of draws at a time: no
        // dense tensor of draws x states)
        // Welford's running mean and sum of squared deviations per state (a draw at a time)
        let rb: Option<Vec<(Vec<f64>, Vec<f64>)>> = if opts.m >= 0 {
            let mut acc: Vec<(Vec<f64>, Vec<f64>)> = part
                .n_states()
                .iter()
                .map(|&k| (vec![0f64; k], vec![0f64; k]))
                .collect();
            let mut seen = vec![0usize; part.sugars.len()];
            let invalid = self.state_mass_batches(
                g,
                vals,
                part,
                opts.m as usize,
                opts.seed,
                opts.batch,
                |l, _i0, rows| {
                    for row in rows {
                        seen[l] += 1;
                        let cnt = seen[l] as f64;
                        for (j, &v) in row.iter().enumerate() {
                            let delta = v - acc[l].0[j];
                            acc[l].0[j] += delta / cnt;
                            acc[l].1[j] += delta * (v - acc[l].0[j]);
                        }
                    }
                },
            );
            if invalid > 0 {
                return Err(Error::Invalid(format!(
                    "populations: {invalid} re-drawn linkage heads had non-finite or empty cell masses (the model's output is not a distribution)"
                )));
            }
            Some(acc)
        } else {
            None
        };
        let support = self.flank.as_ref().map(|tb| link_support(&g.glycan, t, tb));
        let mut linkages = Vec::new();
        let mut flags = Vec::new();
        for (l, &s) in part.sugars.iter().enumerate() {
            let k = part.n_states()[l];
            let cnt: Vec<f64> = {
                let mut c = vec![0f64; k];
                for st in &states {
                    c[st[l]] += 1.0;
                }
                c.iter().map(|v| v / n as f64).collect()
            };
            let ci: Vec<(f64, f64)> = cnt
                .iter()
                .map(|&c| jeffreys_interval(c * n as f64, n as f64, 0.95))
                .collect();
            let (p, se, lo, hi);
            match &rb {
                Some(acc) => {
                    let nf = n as f64;
                    p = acc[l].0.clone();
                    // sample sd from the running sum of squared deviations
                    se = (0..k)
                        .map(|j| {
                            if n > 1 {
                                ((acc[l].1[j] / (nf - 1.0)).max(0.0) / nf).sqrt()
                            } else {
                                f64::NAN
                            }
                        })
                        .collect::<Vec<_>>();
                    // normal interval, never below 3/n above; with no spread among the draws (a state no draw reached, or a constant
                    // mass) the interval of the counts, widened to hold the estimate
                    lo = (0..k)
                        .map(|j| {
                            if se[j] > 0.0 {
                                (p[j] - 1.96 * se[j]).clamp(0.0, 1.0)
                            } else {
                                ci[j].0.min(p[j])
                            }
                        })
                        .collect::<Vec<_>>();
                    hi = (0..k)
                        .map(|j| {
                            if se[j] > 0.0 {
                                (p[j] + 1.96 * se[j]).max(3.0 / n as f64).clamp(0.0, 1.0)
                            } else {
                                ci[j].1.max(p[j])
                            }
                        })
                        .collect::<Vec<_>>();
                }
                None => {
                    p = cnt.clone();
                    se = cnt
                        .iter()
                        .map(|&c| {
                            if n > 1 {
                                (c * (1.0 - c) / n as f64).sqrt()
                            } else {
                                f64::NAN
                            }
                        })
                        .collect();
                    lo = ci.iter().map(|c| c.0).collect();
                    hi = ci.iter().map(|c| c.1).collect();
                }
            }
            let (sup, label, flag) = match &support {
                Some(sp) => (sp[s].count, sp[s].label.clone(), sp[s].flag),
                None => (-1, "?".to_string(), Support::Unknown),
            };
            linkages.push(LinkagePopulation {
                child: s,
                parent: t.parent[s],
                label,
                support: sup,
                flag,
                angles_deg: (0..k).map(|c| part.state_angles_deg(l, c)).collect(),
                p,
                se,
                lo,
                hi,
                p_counting: cnt,
                estimator: match opts.m {
                    m if m > 0 => format!("nested-rb({m})"),
                    0 => "rb-last".to_string(),
                    _ => "counting".to_string(),
                },
            });
        }
        if let Some(sp) = &support {
            for (s, x) in sp.iter().enumerate() {
                if x.count == -2 || x.flag == Support::Ok {
                    continue;
                }
                let what = match x.flag {
                    Support::Unseen => "has no training glycan".to_string(),
                    Support::Rare => format!("has only {} training glycans", x.count),
                    _ => "could not be matched to the training table".to_string(),
                };
                flags.push(format!(
                    "linkage {} (sugar {s}) {what}: populations involving it are over-confident or wrong more often than for common linkages",
                    x.label
                ));
            }
        }
        // shape basins of the unrelaxed draws
        let feats: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let x = self.rebuild(g, &vals[i * r * nv..(i + 1) * r * nv]);
                Self::ring_distances(g, &x)
            })
            .collect();
        let (sb, lab) = match shape_basins {
            Some(sb) => {
                if !sb.is_valid_for(feats[0].len()) {
                    return Err(Error::Invalid("shape_basins: the centres do not match the ring-centroid distances of this glycan".into()));
                }
                (sb.clone(), sb.assign(&feats)?)
            }
            None => ShapeBasins::fit(&feats, opts.k_shape.min(r.max(1)), opts.seed),
        };
        let kb = sb.centres.len();
        let mut counts = vec![0usize; kb];
        for &l in &lab {
            counts[l] += 1;
        }
        let p: Vec<f64> = counts.iter().map(|&c| c as f64 / n as f64).collect();
        let ci: Vec<(f64, f64)> = counts
            .iter()
            .map(|&c| jeffreys_interval(c as f64, n as f64, 0.95))
            .collect();
        let medoid: Vec<i64> = (0..kb)
            .map(|j| {
                (0..n)
                    .filter(|&i| lab[i] == j)
                    .min_by(|&a, &b| {
                        d2(&feats[a], &sb.centres[j]).total_cmp(&d2(&feats[b], &sb.centres[j]))
                    })
                    .map_or(-1, |i| i as i64)
            })
            .collect();
        let pmax = p.iter().copied().fold(0.0, f64::max);
        let dg: Vec<f64> = p.iter().map(|&pj| free_energy_kcal(pj, pmax)).collect();
        // the basin of each relaxed conformer, when the ensemble holds the heavy atoms
        let (mut labels_relaxed, mut changed) = (None, f64::NAN);
        if ens.atoms.len() >= g.heavy.len()
            && g.tables
                .rings
                .iter()
                .all(|rg| rg.atoms.iter().all(|a| ens.atoms.contains(a)))
        {
            let pos: std::collections::HashMap<usize, usize> =
                ens.atoms.iter().enumerate().map(|(i, &a)| (a, i)).collect();
            let relaxed: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let x = ens.conformer(i);
                    let cen: Vec<[f64; 3]> = g
                        .tables
                        .rings
                        .iter()
                        .map(|rg| {
                            let mut c = [0f64; 3];
                            for &a in &rg.atoms {
                                for q in 0..3 {
                                    c[q] += x[pos[&a]][q] as f64 / rg.atoms.len() as f64;
                                }
                            }
                            c
                        })
                        .collect();
                    let mut d = Vec::new();
                    for a in 0..cen.len() {
                        for b in a + 1..cen.len() {
                            d.push(
                                ((0..3).map(|q| (cen[a][q] - cen[b][q]).powi(2)).sum::<f64>())
                                    .sqrt(),
                            );
                        }
                    }
                    d
                })
                .collect();
            let lr = sb.assign(&relaxed)?;
            changed = lr.iter().zip(&lab).filter(|(a, b)| a != b).count() as f64 / n as f64;
            labels_relaxed = Some(lr);
        }
        Ok(Populations {
            n,
            linkages,
            shape: ShapePopulation {
                labels: lab,
                p,
                lo: ci.iter().map(|c| c.0).collect(),
                hi: ci.iter().map(|c| c.1).collect(),
                medoid,
                centres: sb.centres,
                dg_kcal: dg,
                labels_relaxed,
                frac_changed_by_relaxation: changed,
            },
            flags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centres_of_a_bimodal_torsion() {
        // two clusters of the same size at -60 and 180 degrees
        let mut v = Vec::new();
        for i in 0..200 {
            let e = (i as f64 / 200.0 - 0.5) * 0.2;
            v.push((-60f64).to_radians() + e);
            v.push(PI + e * 1.5);
        }
        let c = torsion_centres(&v, 72, 0.03);
        assert_eq!(c.len(), 2, "{c:?}");
        assert!((c[0] - (-60f64).to_radians()).abs() < 0.02, "{c:?}");
        assert!((wrap(c[1] - PI)).abs() < 0.02, "{c:?}");
        assert_eq!(nearest((-70f64).to_radians(), &c), 0);
        assert_eq!(nearest(170f64.to_radians(), &c), 1);
        // the cells meet halfway
        let arcs = cell_arcs(&c);
        assert!(
            (arcs[0].1 - arcs[1].0 - TWO_PI).abs() < 1e-9 || (arcs[1].0 - arcs[0].1).abs() < 1e-9
        );
        // a cell holding less than 3 % is not a cell
        let mut w = v.clone();
        w.extend(std::iter::repeat_n(60f64.to_radians(), 8));
        assert_eq!(torsion_centres(&w, 72, 0.03).len(), 2);
    }

    #[test]
    fn the_cells_of_a_circle_meet_halfway() {
        // centres -2, 1 and 2.5: the boundaries are the midpoints of neighbouring centres, the last wrapping through pi
        let arcs = cell_arcs(&[-2.0, 1.0, 2.5]);
        let wrap_mid = (2.5 + (-2.0 + TWO_PI)) / 2.0;
        let want = [(wrap_mid - TWO_PI, -0.5), (-0.5, 1.75), (1.75, wrap_mid)];
        assert_eq!(arcs.len(), want.len());
        for (a, w) in arcs.iter().zip(&want) {
            assert!(
                (a.0 - w.0).abs() < 1e-12 && (a.1 - w.1).abs() < 1e-12,
                "{a:?} vs {w:?}"
            );
        }
        assert!(cell_arcs(&[]).is_empty());
        assert_eq!(cell_arcs(&[0.3]), vec![(-PI, PI)]);
    }

    #[test]
    fn the_arc_masses_of_a_sharp_component_sit_in_its_own_cell() {
        let gl = gauss_legendre(48);
        // one component at +1 rad (sin, cos of 1), kappa e^6
        let lg: Vec<f32> = vec![0.0, 1f32.sin(), 1f32.cos(), 6.0];
        let arcs = cell_arcs(&[-2.0, 1.0, 2.5]);
        let m = vm_mixture_arc_masses(&lg, 1, [-3.0, 7.5], &arcs, &gl);
        assert!(m[1] > 0.9999 && m[0] < 1e-6 && m[2] < 1e-6, "{m:?}");
        // a non-finite head gives NaN, not a mass
        let bad = vm_mixture_arc_masses(
            &[f32::NEG_INFINITY, 0.0, 1.0, 1.0],
            1,
            [-3.0, 7.5],
            &arcs,
            &gl,
        );
        assert!(bad.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        let (x, w) = gauss_legendre(48);
        let s: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(10)).sum();
        assert!((s - 2.0 / 11.0).abs() < 1e-13, "{s}");
        assert!((w.iter().sum::<f64>() - 2.0).abs() < 1e-13);
    }

    #[test]
    fn arc_masses_of_a_mixture_add_up() {
        let gl = gauss_legendre(48);
        // two components (weights 0.3 / 0.7 in logits), kappa e^2 and e^4
        let lg: Vec<f32> = vec![0.3f32.ln(), 0.7f32.ln(), 0.0, 1.0, 1.0, -1.0, 2.0, 4.0];
        let arcs = [(-PI, -1.0), (-1.0, 0.5), (0.5, 2.0), (2.0, PI)];
        let tot: f64 = arcs
            .iter()
            .map(|&(a, b)| vm_mixture_arc_mass(&lg, 2, [-3.0, 7.5], a, b, &gl))
            .sum();
        assert!((tot - 1.0).abs() < 1e-6, "{tot}");
        assert_eq!(vm_mixture_arc_mass(&lg, 2, [-3.0, 7.5], -PI, PI, &gl), 1.0);
        // the arc across +-pi
        let across = vm_mixture_arc_mass(&lg, 2, [-3.0, 7.5], 2.0, PI + 1.0, &gl);
        let split = vm_mixture_arc_mass(&lg, 2, [-3.0, 7.5], 2.0, PI, &gl)
            + vm_mixture_arc_mass(&lg, 2, [-3.0, 7.5], -PI, -PI + 1.0, &gl);
        assert!((across - split).abs() < 1e-6, "{across} vs {split}");
    }

    #[test]
    fn jeffreys_matches_the_python() {
        // glycoflow.tree.basins.jeffreys_interval
        for (c, n, lo, hi) in [
            (0.0, 10.0, 0.0, 0.21719626750919513),
            (5.0, 10.0, 0.22352867025270529, 0.7764713297472945),
            (50.0, 100.0, 0.4031739508964176, 0.5968260491035822),
            (10.0, 10.0, 0.7828037324908048, 1.0),
            (3.0, 256.0, 0.0033112547874163266, 0.0309402621880977),
            (100.0, 256.0, 0.3323619511895395, 0.451345569086678),
            (1.0, 2048.0, 5.268943970302255e-05, 0.002280000659206249),
        ] {
            let (l, h) = jeffreys_interval(c, n, 0.95);
            assert!(
                (l - lo).abs() < 1e-9 && (h - hi).abs() < 1e-9,
                "{c}/{n}: {l} {h} vs {lo} {hi}"
            );
        }
        assert!((ln_gamma(5.0) - 24f64.ln()).abs() < 1e-12);
        assert!((ln_gamma(0.5) - PI.sqrt().ln()).abs() < 1e-12);
    }

    #[test]
    fn free_energies() {
        assert!((free_energy_kcal(0.5, 1.0) - KT_KCAL * 2f64.ln()).abs() < 1e-12);
        assert_eq!(free_energy_kcal(0.0, 0.5), f64::INFINITY);
        assert_eq!(free_energy_kcal(0.5, 0.0), f64::NEG_INFINITY);
        assert!(free_energy_kcal(0.0, 0.0).is_nan());
    }

    #[test]
    fn kmeans_finds_separated_blobs() {
        let mut rng = SplitMix64::new(3);
        let mut x = Vec::new();
        for c in [0.0, 10.0, 20.0] {
            for _ in 0..50 {
                x.push(vec![
                    c + rng.uniform_f64() - 0.5,
                    c + rng.uniform_f64() - 0.5,
                ]);
            }
        }
        let (sb, lab) = ShapeBasins::fit(&x, 3, 0);
        assert_eq!(sb.centres.len(), 3);
        let mut counts = [0; 3];
        for &l in &lab {
            counts[l] += 1;
        }
        assert_eq!(counts, [50, 50, 50]);
        assert_eq!(sb.assign(&x).unwrap(), lab);
    }
}
