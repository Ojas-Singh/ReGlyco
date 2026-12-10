//! What the map says about a fit (support test, density gate, density of every residue), the
//! records of its stages, and the linkage torsions against GlycoFlow's samples.

use std::collections::{BTreeMap, BTreeSet};

use glysys::{ResidueId, Structure};
use reglyco_density::DensityMap;
use serde_json::{Value, json};

use crate::infer::{DENSITY_GATE, DensityLevels, Gate, density_gate, statistical_support};
use crate::problem::{SiteProblem, V3, dihedral};
use crate::workflow::{SiteFit, WorkflowOptions};

/// What the map says about a fit: the support test, the density gate, and the density of every
/// residue (fraction of the way from the solvent to the protein level).
pub(super) struct Assessed {
    pub(super) statistical: Vec<String>,
    pub(super) gate: Gate,
    pub(super) levels: Option<DensityLevels>,
    pub(super) density: BTreeMap<String, f64>,
}

impl Assessed {
    /// Residues the map supports on their own: they pass the support test and their density is
    /// at least [`DENSITY_GATE`] of the way from the solvent to the protein level.
    pub(super) fn supported(&self) -> BTreeSet<String> {
        self.statistical
            .iter()
            .filter(|p| self.density.get(*p).is_none_or(|f| *f >= DENSITY_GATE))
            .cloned()
            .collect()
    }
}

/// Share of its density a residue may lose to the growth of the glycan before the growth is refused.
pub(super) const DENSITY_LOSS: f64 = 0.2;

/// Whether a residue that is in density in `before` has lost more than [`DENSITY_LOSS`] of it in `after`.
pub(super) fn loses_density(before: &BTreeMap<String, f64>, after: &BTreeMap<String, f64>) -> bool {
    before.iter().any(|(path, &level)| {
        level >= DENSITY_GATE
            && after
                .get(path)
                .is_some_and(|&now| now < (1.0 - DENSITY_LOSS) * level)
    })
}

pub(super) fn residue_paths(fit: &SiteFit) -> BTreeSet<String> {
    let p = &fit.problem;
    (0..p.n_atoms)
        .filter(|&i| p.keep[i])
        .map(|i| p.glycan.res_paths[i].clone())
        .collect()
}

pub(super) fn assess(fit: &SiteFit, map: &DensityMap, options: &WorkflowOptions) -> Assessed {
    let p = &fit.problem;
    let env: Vec<V3> = fit.site.environment.iter().map(|a| a.position).collect();
    let levels = DensityLevels::new(map, p, &env);
    let (statistical, root_gain) = statistical_support(
        p,
        &fit.outcome,
        options.fit.support_base,
        options.fit.support_per_torsion,
    );
    let x = &fit.outcome.basins[fit.outcome.best].x;
    let gate = density_gate(p, x, map, levels.as_ref(), &statistical, root_gain);
    let mut density = BTreeMap::new();
    if let Some(l) = &levels {
        for path in residue_paths(fit) {
            let pts: Vec<V3> = (0..p.n_atoms)
                .filter(|&i| p.keep[i] && p.glycan.res_paths[i] == path)
                .map(|i| x[i])
                .collect();
            if let Some(f) = l.fraction(map, &pts) {
                density.insert(path, f);
            }
        }
    }
    Assessed {
        statistical,
        gate,
        levels,
        density,
    }
}

pub(super) fn stage_record(
    label: &str,
    sequence: &str,
    fit: &SiteFit,
    a: &Assessed,
    seconds: f64,
) -> Value {
    let best = &fit.outcome.basins[fit.outcome.best];
    json!({
        "stage": label, "sequence": sequence, "seconds": seconds,
        "objective": best.terms.total, "loglik": best.terms.loglik, "restraint": best.e_restraint,
        "from_known": best.from_known, "basins": fit.outcome.basins.len(),
        "data_weight": best.data_weight,
        "statistical": a.statistical, "supported": a.supported(),
        "density": a.density, "root_gain": a.gate.root_gain,
    })
}

pub(super) fn distance(a: V3, b: V3) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

pub(super) fn atom_at(structure: &Structure, residue: &ResidueId, name: &str) -> Option<V3> {
    let p = structure.atom_position(structure.find_atom(residue, name)?)?;
    Some([p.x, p.y, p.z])
}

/// Width in degrees of the bins GlycoFlow's samples of a torsion are counted in.
pub(super) const TORSION_BIN: f64 = 10.0;

/// The torsions of the glycosidic linkages (phi, psi and the omega of a 1-6 linkage) in the model
/// and in the deposit, against what GlycoFlow generates for the glycan: the angle, its percentile
/// (the share of GlycoFlow's samples that are less likely than it) and the samples themselves,
/// counted in bins of `TORSION_BIN` degrees from -180.
pub(super) fn linkage_torsions(p: &SiteProblem, deposit: &[Option<V3>], x: &[V3]) -> Vec<Value> {
    let Some(prior) = p.prior.as_ref() else {
        return Vec::new();
    };
    let paths = &p.glycan.res_paths;
    let quads = &p.glycan.topology.quads;
    let mut neighbours = vec![Vec::new(); p.n_atoms];
    for &[a, b] in &p.glycan.bonds {
        neighbours[a].push(b);
        neighbours[b].push(a);
    }
    let parent_of: BTreeMap<&str, &str> = quads
        .iter()
        .filter(|q| paths[q[1]] != paths[q[2]])
        .map(|q| (paths[q[2]].as_str(), paths[q[1]].as_str()))
        .collect();
    let bridging = |i: usize| {
        p.glycan.elements[i] == "O" && neighbours[i].iter().any(|&j| paths[j] != paths[i])
    };
    // the residue a torsion carries, when it is one of its linkage to the parent
    let linkage = |t: usize| -> Option<(&'static str, &str)> {
        let [_, b, c, _] = quads[t];
        if paths[b] != paths[c] {
            return Some(("phi", paths[c].as_str()));
        }
        let child = p.glycan.topology.distal[t]
            .iter()
            .map(|&i| paths[i].as_str())
            .find(|r| parent_of.get(r) == Some(&paths[c].as_str()))?;
        Some((if bridging(c) { "psi" } else { "omega" }, child))
    };
    let fit: Vec<f64> = quads
        .iter()
        .map(|q| dihedral(x[q[0]], x[q[1]], x[q[2]], x[q[3]]))
        .collect();
    let dep: Vec<Option<f64>> = quads
        .iter()
        .map(|q| {
            Some(dihedral(
                deposit[q[0]]?,
                deposit[q[1]]?,
                deposit[q[2]]?,
                deposit[q[3]]?,
            ))
        })
        .collect();
    let fit_pct = prior.percentiles(&fit);
    let dep_pct = prior.percentiles(&dep.iter().map(|v| v.unwrap_or(0.0)).collect::<Vec<_>>());
    let heavy = p.heavy_torsions();
    let bins = (360.0 / TORSION_BIN) as usize;
    (0..quads.len())
        .filter(|&t| heavy[t])
        .filter_map(|t| {
            let (kind, child) = linkage(t)?;
            if child == "agl" || paths[quads[t][1]] == "agl" {
                return None;
            }
            let mut counts = vec![0u32; bins];
            for s in 0..prior.n_samples {
                let deg = prior.samples[s * prior.n_torsions + t].to_degrees();
                let bin = ((deg + 180.0).rem_euclid(360.0) / TORSION_BIN) as usize;
                counts[bin.min(bins - 1)] += 1;
            }
            Some(json!({
                "kind": kind, "path": child,
                "atoms": quads[t].iter().map(|&i| p.glycan.atom_names[i].as_str()).collect::<Vec<_>>(),
                "fit": fit[t].to_degrees(), "fit_percentile": fit_pct[t],
                "deposit": dep[t].map(f64::to_degrees),
                "deposit_percentile": dep[t].map(|_| dep_pct[t]),
                "samples": counts,
            }))
        })
        .collect()
}
