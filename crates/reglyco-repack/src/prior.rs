//! What the PDB-wide refit says about a glycosylated asparagine before the
//! pocket is looked at: the density of (χ1, χ2) given the backbone's φ and ψ,
//! and the density of the glycosidic φ. Both are circular kernel estimates
//! over training sites (`tables/stage1_prior.json`).

use std::sync::OnceLock;

use crate::glyco::Free;

#[derive(Debug, serde::Deserialize)]
pub struct Prior {
    kappa_bb: f64,
    kappa: f64,
    min_same_sugar: usize,
    chi1: Vec<f64>,
    chi2: Vec<f64>,
    phi: Vec<f64>,
    is_nag: Vec<u8>,
    bb_phi: Vec<Option<f64>>,
    bb_psi: Vec<Option<f64>>,
}

fn von_mises(delta: f64, kappa: f64) -> f64 {
    kappa * (delta.cos() - 1.0)
}

impl Prior {
    /// The prior of the frozen pipeline.
    pub fn frozen() -> &'static Prior {
        static PRIOR: OnceLock<Prior> = OnceLock::new();
        PRIOR.get_or_init(|| {
            serde_json::from_str(include_str!("../tables/stage1_prior.json"))
                .expect("the bundled prior table is valid")
        })
    }

    /// Number of training sites behind the estimate.
    pub fn rows(&self) -> usize {
        self.chi1.len()
    }

    /// For each candidate: log p(χ1, χ2 | backbone φ, ψ) and log p(glycosidic φ).
    pub fn log_densities(
        &self,
        backbone: [Option<f64>; 2],
        candidates: &[Free],
    ) -> Vec<(f64, f64)> {
        // Training sites weighted by how alike their backbone is; a site
        // whose own φ or ψ is undefined (a chain end) counts as far away.
        let mut weights = vec![0.0f64; self.rows()];
        for (site, reference) in [(backbone[0], &self.bb_phi), (backbone[1], &self.bb_psi)] {
            let Some(site) = site.filter(|angle| angle.is_finite()) else {
                continue;
            };
            for (weight, angle) in weights.iter_mut().zip(reference) {
                *weight += angle.map_or(-self.kappa_bb, |angle| {
                    von_mises(angle - site, self.kappa_bb)
                });
            }
        }
        let top = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for weight in &mut weights {
            *weight = (*weight - top).exp();
            total += *weight;
        }
        for weight in &mut weights {
            *weight /= total;
        }
        // The φ of the linkage depends on the sugar: GlcNAc sites when there are enough.
        let nag = self.is_nag.iter().filter(|flag| **flag == 1).count() >= self.min_same_sugar;
        let phi_rows = (0..self.rows())
            .filter(|row| !nag || self.is_nag[*row] == 1)
            .map(|row| self.phi[row])
            .collect::<Vec<_>>();
        // Candidates share few distinct (χ1, χ2) pairs and φ values: evaluate each once.
        let mut chi_cache: Vec<((u64, u64), f64)> = Vec::new();
        let mut phi_cache: Vec<(u64, f64)> = Vec::new();
        candidates
            .iter()
            .map(|free| {
                let key = (free[0].to_bits(), free[1].to_bits());
                let chi = match chi_cache.iter().find(|(k, _)| *k == key) {
                    Some((_, value)) => *value,
                    None => {
                        let sum: f64 = (0..self.rows())
                            .map(|row| {
                                weights[row]
                                    * (von_mises(free[0] - self.chi1[row], self.kappa)
                                        + von_mises(free[1] - self.chi2[row], self.kappa))
                                    .exp()
                            })
                            .sum();
                        let value = (sum + 1e-9).ln();
                        chi_cache.push((key, value));
                        value
                    }
                };
                let key = free[3].to_bits();
                let link = match phi_cache.iter().find(|(k, _)| *k == key) {
                    Some((_, value)) => *value,
                    None => {
                        let mean = phi_rows
                            .iter()
                            .map(|phi| von_mises(free[3] - phi, self.kappa).exp())
                            .sum::<f64>()
                            / phi_rows.len().max(1) as f64;
                        let value = (mean + 1e-9).ln();
                        phi_cache.push((key, value));
                        value
                    }
                };
                (chi, link)
            })
            .collect()
    }
}
