//! From terms to a choice: the Stage-1 score of every candidate, a diverse
//! short list, and the final pick among relaxed candidates.

use std::sync::OnceLock;

use crate::features::{NAMES, Terms};
use crate::glyco::Free;

#[derive(Debug, serde::Deserialize)]
struct Selection {
    k: usize,
    used: usize,
    separation_degrees: f64,
    softmax_scale: f64,
    min_well_probability: f64,
}

/// The frozen Stage-1 scorer: a weighted sum of standardized terms.
#[derive(Debug, serde::Deserialize)]
pub struct Scorer {
    names: Vec<String>,
    mean: Vec<f64>,
    std: Vec<f64>,
    weights: Vec<f64>,
    selection: Selection,
}

impl Scorer {
    pub fn frozen() -> &'static Scorer {
        static SCORER: OnceLock<Scorer> = OnceLock::new();
        SCORER.get_or_init(|| {
            let scorer: Scorer = serde_json::from_str(include_str!("../tables/stage1_scorer.json"))
                .expect("the bundled scorer is valid");
            assert!(
                scorer.names.iter().map(String::as_str).eq(NAMES),
                "the scorer's terms are the crate's terms"
            );
            scorer
        })
    }

    /// Higher is better.
    pub fn score(&self, terms: &Terms) -> f64 {
        (0..terms.len())
            .map(|j| (terms[j] - self.mean[j]) / self.std[j] * self.weights[j])
            .sum()
    }

    /// Candidates kept for relaxation ([`Self::relaxed`] of them are used).
    pub fn shortlist(&self) -> usize {
        self.selection.k
    }

    /// Candidates the frozen protocol relaxes and reranks.
    pub fn relaxed(&self) -> usize {
        self.selection.used
    }

    /// The best `k` candidates that differ: the best of every χ1 well the
    /// score gives at least 1% to, then by score, skipping any candidate
    /// within 25° (in χ1, χ2) of one already kept.
    pub fn diverse(&self, scores: &[f64], free: &[Free], k: usize) -> Vec<usize> {
        // Wells for the selection: gauche−, gauche+, trans.
        let centres = [
            -60.0f64.to_radians(),
            60.0f64.to_radians(),
            std::f64::consts::PI,
        ];
        let well = |chi1: f64| {
            (0..3)
                .max_by(|a, b| {
                    (chi1 - centres[*a])
                        .cos()
                        .total_cmp(&(chi1 - centres[*b]).cos())
                })
                .expect("three wells")
        };
        let scaled = scores
            .iter()
            .map(|s| self.selection.softmax_scale * s)
            .collect::<Vec<_>>();
        let top = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total = top + scaled.iter().map(|s| (s - top).exp()).sum::<f64>().ln();
        let mut well_probability = [0.0f64; 3];
        for (s, f) in scaled.iter().zip(free) {
            well_probability[well(f[0])] += (s - total).exp();
        }
        let mut picked: Vec<usize> = Vec::new();
        let mut wells = [0usize, 1, 2];
        wells.sort_by(|a, b| well_probability[*b].total_cmp(&well_probability[*a]));
        for w in wells {
            if well_probability[w] >= self.selection.min_well_probability && picked.len() < k {
                let best = (0..scores.len())
                    .filter(|i| well(free[*i][0]) == w)
                    .max_by(|a, b| scores[*a].total_cmp(&scores[*b]).then(b.cmp(a)));
                if let Some(best) = best {
                    picked.push(best);
                }
            }
        }
        let mut order = (0..scores.len()).collect::<Vec<_>>();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        let apart = |a: f64, b: f64| (a - b).sin().atan2((a - b).cos()).to_degrees().abs();
        for i in order {
            if picked.len() >= k {
                break;
            }
            if picked.iter().all(|p| {
                apart(free[i][0], free[*p][0]).hypot(apart(free[i][1], free[*p][1]))
                    >= self.selection.separation_degrees
            }) {
                picked.push(i);
            }
        }
        picked
    }
}

/// The frozen rerank of relaxed candidates: their energy against the best,
/// the packer's two readings of the amide, and the backbone prior.
#[derive(Debug, serde::Deserialize)]
pub struct Rerank {
    weights: [f64; 4],
    energy_cap: f64,
    candidates: usize,
}

impl Rerank {
    pub fn frozen() -> &'static Rerank {
        static RERANK: OnceLock<Rerank> = OnceLock::new();
        RERANK.get_or_init(|| {
            serde_json::from_str(include_str!("../tables/rerank.json"))
                .expect("the bundled rerank weights are valid")
        })
    }

    /// The value of each candidate (higher is better). `energies` are the
    /// relaxed energies in kcal/mol, `None` for a candidate that could not be
    /// relaxed; `terms` the Stage-1 terms of the same candidates.
    pub fn values(&self, energies: &[Option<f64>], terms: &[Terms]) -> Vec<f64> {
        let n = energies.len().min(terms.len()).min(self.candidates);
        let lowest = energies[..n]
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        (0..n)
            .map(|k| {
                // A candidate that failed sits at the cap.
                let above = energies[k].map_or(self.energy_cap, |energy| {
                    (energy - lowest).min(self.energy_cap)
                });
                -above * self.weights[0]
                    + (terms[k][0] + terms[k][1]) * self.weights[1]
                    + (terms[k][0] + terms[k][2]) * self.weights[2]
                    + terms[k][3] * self.weights[3]
            })
            .collect()
    }

    /// Index of the chosen candidate.
    pub fn choose(&self, energies: &[Option<f64>], terms: &[Terms]) -> Option<usize> {
        let values = self.values(energies, terms);
        (0..values.len()).max_by(|a, b| values[*a].total_cmp(&values[*b]).then(b.cmp(a)))
    }
}
