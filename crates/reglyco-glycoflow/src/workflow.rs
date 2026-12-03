//! End-to-end workflow: sites of a model + a density map -> fitted structure, candidate models,
//! JSON report and validation. Used by `reglyco refine --objective density`.

use std::path::Path;
use web_time::Instant;

use glycoflow_core::sampler::Sampler;
use glysys::{ResidueId, Structure};
use reglyco_density::{DensityMap, DensityScoreOptions, DensityScorer, DensityTarget};
use reglyco_validate::{
    ValidationOptions, ValidationReport, validate_with_density, validate_with_options,
};
use serde_json::{Value, json};

use crate::cartesian::cartesian_refine;
use crate::error::{Result, invalid, write_file};
use crate::evaluation::{Recovery, recovery};
use crate::model::GlycoflowModel;
use crate::output::{
    PlacedGlycan, ResidueNaming, candidates_pdb, fitted_structure, overlapping_water_count,
    residue_naming,
};
use crate::pipeline::{
    Basin, FitConfig, FitOutcome, FitPreset, PriorConfig, SigmaCalibration, build_prior,
    calibrate_sigma, density_problem, fit_site, prior_deviation, reselect,
};
use crate::problem::{Pose, ProblemOptions, SiteProblem, V3};
use crate::site::{CrystalInput, Site, SiteOptions, deposited_glycan_with, load_site};
use crate::support::{subtree_support, unsupported_torsions};
use crate::symmetry::{UnitCell, parse_cryst1, parse_resolution};

/// One site to fit.
#[derive(Debug, Clone)]
pub struct SiteRequest {
    pub residue: ResidueId,
    /// GLYCAM sequence to fit; default: the deposited glycan's
    pub sequence: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct WorkflowOptions {
    pub fit: FitConfig,
    pub prior: PriorConfig,
    pub problem: ProblemOptions,
    pub site: SiteOptions,
    /// atom width; default: calibrated on the protein around each site
    pub sigma: Option<f64>,
    /// map resolution; default: the model's REMARK 2 record
    pub resolution: Option<f64>,
    /// watches every fit (progress, search trajectories); none by default
    pub observer: crate::observer::Observer,
    /// also weight the retained basins into a maximum-entropy ensemble (`maxent`): a description
    /// of the site next to the single pose, which stays the model; off by default
    pub maxent: bool,
    /// evaluation only: also start a basin at the deposited glycan's pose
    /// (`evaluation::deposited_pose`), so the fit reports the best pose the pipeline reaches from
    /// the deposit; off by default
    pub seed_deposit: bool,
    /// atom positions known before the fit (`known`: a deposited model, an earlier fit of a smaller
    /// glycan): their pose joins the search basins and they join the Cartesian refinement, so the
    /// selected model is never worse by the objective than the known one with ideal geometry
    pub known: Option<crate::known::KnownAtoms>,
    /// inference: fit every candidate even when the map does not support the candidates' shared
    /// reducing-end residue on its own (`infer::glycan_from_density`); off by default
    pub infer_without_root_check: bool,
}

impl WorkflowOptions {
    /// Default options with the fit and prior settings of `preset`.
    pub fn with_preset(preset: FitPreset) -> Self {
        Self {
            fit: preset.fit(),
            prior: preset.prior(),
            ..Self::default()
        }
    }

    /// Replace the fit and prior settings by those of `preset`, keeping the seed and the prior
    /// cache.
    pub fn set_preset(&mut self, preset: FitPreset) {
        let (seed, cache) = (self.fit.seed, self.prior.cache.take());
        self.fit = preset.fit();
        self.fit.seed = seed;
        self.prior = preset.prior();
        self.prior.cache = cache;
    }
}

pub struct WorkflowInput<'a> {
    /// the input model, deposited glycans included
    pub structure: &'a Structure,
    /// raw PDB text of the input (CRYST1 and REMARK 2 records)
    pub structure_text: Option<&'a str>,
    pub map: &'a DensityMap,
    pub sites: Vec<SiteRequest>,
    pub model: &'a GlycoflowModel,
    pub options: WorkflowOptions,
}

/// Everything known about one fitted site.
pub struct SiteFit {
    pub site: Site,
    pub problem: SiteProblem,
    pub outcome: FitOutcome,
    pub naming: Vec<ResidueNaming>,
    pub sigma: SigmaCalibration,
    pub sigma_source: String,
    pub resolution: f64,
    pub recovery: Option<Recovery>,
    pub preparation_seconds: f64,
    pub prior_seconds: f64,
    pub prior_network_evaluations: usize,
    /// the retained basins as a weighted ensemble (with `WorkflowOptions::maxent`)
    pub maxent: Option<crate::maxent::MaxEntEnsemble>,
}

pub struct WorkflowResult {
    pub fits: Vec<SiteFit>,
    /// protein with every target glycan removed
    pub protein: Structure,
    pub fitted: Structure,
    pub candidates_pdb: String,
    pub report: Value,
    pub validation: Option<ValidationReport>,
    pub validation_error: Option<String>,
}

/// Peak resident memory of this process (MB), Linux only.
pub fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

/// Crystal information of a model (CRYST1) and its map header, for the symmetry policy.
pub fn crystal_input(text: Option<&str>, map: &DensityMap) -> CrystalInput {
    let m = map.metadata();
    CrystalInput {
        cryst1: text.and_then(parse_cryst1),
        map_cell: UnitCell::new(
            m.cell_lengths_angstrom[0],
            m.cell_lengths_angstrom[1],
            m.cell_lengths_angstrom[2],
            m.cell_angles_degrees[0],
            m.cell_angles_degrees[1],
            m.cell_angles_degrees[2],
        ),
        map_space_group: Some(m.space_group),
        map_full_cell: map.is_full_unit_cell(),
    }
}

/// A site ready for a fit: its problem with the prior set, and the sampler of its glycan.
struct Prepared<'m> {
    site: Site,
    problem: SiteProblem,
    sampler: Sampler<'m>,
    sigma: SigmaCalibration,
    sigma_source: String,
    resolution: f64,
    preparation_seconds: f64,
    prior_seconds: f64,
    prior_network_evaluations: usize,
}

fn prepare<'m>(input: &WorkflowInput<'m>, request: &SiteRequest) -> Result<Prepared<'m>> {
    let options = &input.options;
    let t0 = Instant::now();
    let crystal = crystal_input(input.structure_text, input.map);
    let site_options = SiteOptions {
        sequence: request.sequence.clone(),
        ..options.site.clone()
    };
    let site = load_site(input.structure, &request.residue, &crystal, &site_options)?;
    let resolution = options
        .resolution
        .or_else(|| input.structure_text.and_then(parse_resolution))
        .ok_or_else(|| invalid("map resolution unknown: the model has no REMARK 2 RESOLUTION record; pass --density-resolution"))?;
    let (sigma, sigma_source) = match options.sigma {
        Some(s) => (
            SigmaCalibration {
                selected: s,
                curve: Vec::new(),
            },
            "given".to_string(),
        ),
        None => (
            calibrate_sigma(&site, input.map, resolution)?,
            "calibrated on the protein shell 4-12 A from the link atom".to_string(),
        ),
    };
    let mut problem = density_problem(
        &site,
        input.model,
        input.map,
        sigma.selected,
        resolution,
        &options.problem,
    )?;
    problem.observer = options.observer.clone();
    let sampler = Sampler::for_glycan(&input.model.net, &problem.glycan, &input.model.meta.vocab)?;
    let preparation_seconds = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut prior_network_evaluations = 0;
    if options.prior.enabled && problem.n_torsions > 0 {
        if let Some(o) = options.observer.get() {
            o.stage("prior");
        }
        problem.prior = Some(build_prior(&problem, &sampler, &options.prior)?);
        prior_network_evaluations = options.prior.n_samples * options.prior.steps;
    }
    let prior_seconds = t1.elapsed().as_secs_f64();
    Ok(Prepared {
        site,
        problem,
        sampler,
        sigma,
        sigma_source,
        resolution,
        preparation_seconds,
        prior_seconds,
        prior_network_evaluations,
    })
}

/// Fit one site.
/// Alternatives tried when the selected pose fails validation (`fit_one`).
pub const VALID_ALTERNATIVES: usize = 5;

pub fn fit_one(
    input: &WorkflowInput,
    request: &SiteRequest,
    protein: &Structure,
) -> Result<SiteFit> {
    let options = &input.options;
    let Prepared {
        site,
        mut problem,
        sampler,
        sigma,
        sigma_source,
        resolution,
        preparation_seconds,
        prior_seconds,
        prior_network_evaluations,
    } = prepare(input, request)?;
    let mut fit_config = options.fit.clone();
    if options.seed_deposit
        && let Some(dep) = site.deposited.as_ref()
    {
        let fallback = Pose {
            tau: vec![std::f64::consts::PI; problem.n_torsions],
            psi: problem.link_torsion.start(),
            phi: 0.0,
            template: 0,
        };
        fit_config
            .extra_starts
            .push(crate::evaluation::deposited_pose(&problem, dep, &fallback));
    }
    if let Some(known) = &options.known {
        let start = known.on(&problem);
        let fallback = Pose {
            tau: vec![std::f64::consts::PI; problem.n_torsions],
            psi: problem.link_torsion.start(),
            phi: 0.0,
            template: 0,
        };
        let mut pose = crate::known::pose_from_atoms(&problem, |i| start.x[i], &fallback);
        pose.template = crate::known::start_template(&problem, &start, &pose);
        fit_config.extra_starts.push(pose);
        fit_config.coordinate_start = Some(start);
    }
    let mut outcome = fit_site(&mut problem, &sampler, &fit_config)?;
    let naming = residue_naming(&problem, &site, protein)?;
    // a selected pose that fails validation (a hard overlap the contact energies left) gives way to
    // the best alternative that passes: alternatives lie within `alt_margin` of it, so the map
    // cannot tell them apart
    let passes = |x: &[[f64; 3]]| -> Result<bool> {
        let placed = PlacedGlycan {
            problem: &problem,
            site: &site,
            naming: &naming,
            x,
        };
        let structure = fitted_structure(protein, &[placed])?;
        let options = ValidationOptions {
            focus_sites: vec![site.residue.clone()],
            ..ValidationOptions::default()
        };
        let report = validate_with_options(&structure, &options);
        Ok(report.valid)
    };
    if !passes(&outcome.basins[outcome.best].x)? {
        let best = outcome.best;
        // known positions do not give way to a basin the map tells against
        // (`map_tells_for_known`): the overlap is then the deposit's own (an asparagine built cis to its
        // glycan), and leaving the density would not mend it
        let guarded = |i: usize| {
            let (known, other) = (&outcome.basins[best], &outcome.basins[i]);
            known.from_known
                && crate::pipeline::map_tells_for_known(
                    &fit_config,
                    known.terms.loglik,
                    other.terms.loglik,
                )
        };
        let candidates: Vec<usize> = outcome
            .alternatives
            .iter()
            .copied()
            .filter(|&i| i != best && !guarded(i))
            .take(VALID_ALTERNATIVES)
            .collect();
        for i in candidates {
            if passes(&outcome.basins[i].x)? {
                reselect(&problem, &sampler, &fit_config, &mut outcome, i)?;
                break;
            }
        }
    }
    let recovery = site.deposited.as_ref().map(|dep| {
        let claimed: Vec<String> = std::iter::once("r".to_string())
            .chain(
                outcome
                    .support
                    .iter()
                    .filter(|s| s.supported)
                    .map(|s| s.residue.clone()),
            )
            .collect();
        recovery(&problem, dep, &outcome.basins[outcome.best].x, &claimed)
    });
    let maxent = if options.maxent && outcome.basins.len() >= 2 {
        if let Some(o) = options.observer.get() {
            o.stage("max-ent");
        }
        let members: Vec<Vec<[f64; 3]>> = outcome.basins.iter().map(|b| b.x.clone()).collect();
        Some(crate::maxent::maxent_ensemble(
            &problem,
            &members,
            (0..members.len()).collect(),
        )?)
    } else {
        None
    };
    Ok(SiteFit {
        maxent,
        site,
        problem,
        outcome,
        naming,
        sigma,
        sigma_source,
        resolution,
        recovery,
        preparation_seconds,
        prior_seconds,
        prior_network_evaluations,
    })
}

/// One site with its glycan at given atom positions (`atoms`: the heavy atoms of every residue,
/// such as a model refined elsewhere): no search and no refinement. The result reads as a fit with
/// one basin, scored by the objective that ranks the basins of [`fit_one`], so everything computed
/// from a fit (support, report, comparisons) describes these coordinates. Atoms without a position
/// (hydrogens) follow their residue; `torsions` gives the torsions no position determines
/// (hydroxyl rotamers; default 180 degrees).
pub fn place_one(
    input: &WorkflowInput,
    request: &SiteRequest,
    protein: &Structure,
    atoms: &crate::known::KnownAtoms,
    torsions: Option<&[f64]>,
) -> Result<SiteFit> {
    let config = &input.options.fit;
    let Prepared {
        site,
        mut problem,
        sampler: _,
        sigma,
        sigma_source,
        resolution,
        preparation_seconds,
        prior_seconds,
        prior_network_evaluations,
    } = prepare(input, request)?;
    let t0 = Instant::now();
    // the contact weight `fit_site` leaves on the problem
    let weight = if config.cartesian_steps > 0 {
        config.cartesian_clash_weight
    } else {
        config
            .final_clash_weight
            .unwrap_or(config.search_clash_weight)
    };
    problem.w_env = weight;
    problem.w_self = weight;
    let start = atoms.on(&problem);
    let fallback = Pose {
        tau: match torsions {
            Some(t) if t.len() == problem.n_torsions => t.to_vec(),
            _ => vec![std::f64::consts::PI; problem.n_torsions],
        },
        psi: problem.link_torsion.start(),
        phi: 0.0,
        template: 0,
    };
    let pose = crate::known::pose_from_atoms(&problem, |i| start.x[i], &fallback);
    let x = crate::known::hybrid(&problem, &problem.place(&pose), &start);
    let placed = cartesian_refine(
        &problem,
        &x,
        pose.template,
        0,
        config.cartesian_lr,
        &config.restraints,
    );
    let mut measured = crate::known::pose_from_atoms(&problem, |i| Some(placed.x[i]), &pose);
    measured.psi = placed.psi;
    let support = subtree_support(
        &problem,
        &placed.x,
        config.support_base,
        config.support_per_torsion,
    );
    let outcome = FitOutcome {
        free_torsions: unsupported_torsions(&problem, &support),
        support,
        prior_deviation: prior_deviation(&problem, &placed.x),
        basins: vec![Basin {
            pose: measured,
            x: placed.x,
            terms: placed.terms,
            unrefined: placed.total,
            e_restraint: placed.e_restraint,
            from_known: true,
            objective: placed.total,
            data_weight: 1.0,
            template: pose.template,
        }],
        order: vec![0],
        best: 0,
        completions: Vec::new(),
        alternatives: vec![0],
        counters: problem.counter.snapshot(),
        wall_seconds: t0.elapsed().as_secs_f64(),
        final_contact_weight: weight,
    };
    let naming = residue_naming(&problem, &site, protein)?;
    let recovery = site.deposited.as_ref().map(|dep| {
        let claimed: Vec<String> = std::iter::once("r".to_string())
            .chain(
                outcome
                    .support
                    .iter()
                    .filter(|s| s.supported)
                    .map(|s| s.residue.clone()),
            )
            .collect();
        recovery(&problem, dep, &outcome.basins[0].x, &claimed)
    });
    Ok(SiteFit {
        maxent: None,
        site,
        problem,
        outcome,
        naming,
        sigma,
        sigma_source,
        resolution,
        recovery,
        preparation_seconds,
        prior_seconds,
        prior_network_evaluations,
    })
}

fn deg(v: f64) -> f64 {
    v.to_degrees()
}

/// The `sites[]` entry of `glycoflow-fit.json` for one fitted site.
pub fn site_report(f: &SiteFit, input: &WorkflowInput) -> Value {
    let o = &f.outcome;
    let p = &f.problem;
    let best = &o.basins[o.best];
    let lik = p.observation.as_ref();
    let basins: Vec<Value> = o
        .order
        .iter()
        .enumerate()
        .map(|(rank, &i)| {
            let b = &o.basins[i];
            json!({
                "rank": rank, "basin": i, "objective": b.terms.total, "unrefined_objective": b.unrefined,
                "terms": b.terms, "psi_N_deg": deg(b.pose.psi), "phi_N_deg": deg(b.pose.phi), "template": b.pose.template,
                "torsions_rad": b.pose.tau,
            })
        })
        .collect();
    let alternatives: Vec<Value> = o
        .alternatives
        .iter()
        .filter(|&&i| i != o.best)
        .map(|&i| {
            let b = &o.basins[i];
            json!({
                "basin": i,
                "label": "density-ambiguous alternative (distinct basin within the objective margin; not a calibrated probability)",
                "delta_objective": b.terms.total - best.terms.total,
                "rmsd_to_best": crate::search::rmsd(p, &b.x, &best.x),
                "terms": b.terms,
                "evaluation": f.site.deposited.as_ref().map(|d| recovery(p, d, &b.x, &[])),
            })
        })
        .collect();
    let mut completion_order: Vec<usize> = (0..o.completions.len()).collect();
    completion_order.sort_by(|&a, &b| {
        o.completions[a]
            .terms
            .total
            .total_cmp(&o.completions[b].terms.total)
    });
    let completions: Vec<Value> = completion_order
        .iter()
        .map(|&k| {
            let c = &o.completions[k];
            json!({
                "label": "prior-driven completion of unsupported residues (GlycoFlow inpainting with clash guidance; not fitted to density)",
                "objective": c.terms.total, "e_env": c.terms.e_env, "e_self": c.terms.e_self, "terms": c.terms,
            })
        })
        .collect();
    let density = json!({
        "kind": lik.kind(),
        "constants": crate::pipeline::density_constants(p),
        "radius": p.radius,
        "sigma": f.sigma.selected,
        "sigma_source": f.sigma_source,
        "sigma_curve": f.sigma.curve,
        "resolution": f.resolution,
        "grid_dims": p.grids.dims,
    });
    json!({
        "site": f.site.label(),
        "residue": f.site.residue_name,
        "sequence": f.site.sequence,
        "deposited_residues": f.site.deposited.as_ref().map(|d| d.residues.clone()),
        "naming": f.naming,
        "symmetry": f.site.symmetry,
        "environment_atoms": f.site.environment.len(),
        "site_pairs": p.site_pairs.len(),
        "atoms": p.n_atoms,
        "torsions": p.n_torsions,
        "templates": p.n_templates(),
        "density": density,
        "weights": {"w_env": p.w_env, "w_self": p.w_self, "w_prior": p.w_prior, "amide_kappa": p.amide_kappa},
        "prior": {
            "enabled": p.prior.is_some(),
            "config": input.options.prior,
            "approximation": "product of GlycoFlow per-torsion marginals (von Mises KDE over GlycoFlow samples); torsion couplings ignored",
        },
        "config": input.options.fit,
        "best": {
            "label": "best fit (density objective + GlycoFlow marginal prior)",
            "basin": o.best,
            "objective": best.terms.total,
            "terms": best.terms,
            "psi_N_deg": deg(best.pose.psi),
            "phi_N_deg": deg(best.pose.phi),
            "template": best.pose.template,
            "torsions_rad": best.pose.tau,
            "env_contacts_below_2.2A": crate::evaluation::contacts_below(p, &f.site, &best.x, 2.2),
        },
        "basins": basins,
        "support": o.support,
        "supported_residues": std::iter::once("r".to_string()).chain(o.support.iter().filter(|s| s.supported).map(|s| s.residue.clone())).collect::<Vec<_>>(),
        "unsupported_residues": o.support.iter().filter(|s| !s.supported).map(|s| s.residue.clone()).collect::<Vec<_>>(),
        "free_torsions": o.free_torsions.iter().filter(|f| **f).count(),
        "alternatives": alternatives,
        "completions": completions,
        "costs": {
            "network_evaluations": o.counters.network_evaluations,
            "prior_network_evaluations": f.prior_network_evaluations,
            "objective_evaluations": o.counters.objective_evaluations,
            "objective_gradient_evaluations": o.counters.objective_gradient_evaluations,
            "stages_seconds": o.counters.stages,
            "fit_seconds": o.wall_seconds,
            "final_contact_weight": o.final_contact_weight,
            "prior_deviation": o.prior_deviation,
            "preparation_seconds": f.preparation_seconds,
            "prior_seconds": f.prior_seconds,
            "device": input.model.device,
        },
        "maxent": f.maxent.as_ref().map(|m| json!({
            "note": "the retained basins weighted to maximise loglik(w) - theta KL(w || uniform); read at half the members' effective sample size. A description next to the single pose, not a better model of it; the gain is in-sample.",
            "weights": m.at_half.weights,
            "effective_sample_size": m.at_half.ess,
            "theta": m.at_half.theta,
            "loglik": m.at_half.mixture.loglik,
            "best_pose_loglik": m.best_pose_loglik,
            "flat_average_loglik": m.flat.loglik,
            "gain_ratio": m.gain_ratio,
            "curve": m.curve.iter().map(|p| json!({"theta": p.theta, "ess": p.ess, "loglik": p.mixture.loglik, "kl": p.kl})).collect::<Vec<_>>(),
        })),
        "evaluation": f.recovery.as_ref().map(|r| json!({
            "note": "in-place RMSD to the deposited glycan (evaluation only; never used by the fit)",
            "recovery": r,
        })),
    })
}

/// Run the workflow on every requested site.
pub fn run(input: &WorkflowInput) -> Result<WorkflowResult> {
    let started = Instant::now();
    if input.sites.is_empty() {
        return Err(invalid("no site to fit"));
    }
    // protein without any target glycan (other glycans and ligands stay)
    let mut protein = input.structure.clone();
    let mut remove = std::collections::BTreeSet::new();
    for request in &input.sites {
        if let Some(d) = deposited_glycan_with(
            input.structure,
            &request.residue,
            input.options.site.lenient_links,
        )? {
            remove.extend(d.residue_ids());
        }
    }
    protein.remove_residues(&remove);
    let mut fits = Vec::new();
    for request in &input.sites {
        fits.push(fit_one(input, request, &protein)?);
    }
    let best_glycans: Vec<PlacedGlycan> = fits
        .iter()
        .map(|f| PlacedGlycan {
            problem: &f.problem,
            site: &f.site,
            naming: &f.naming,
            x: &f.outcome.basins[f.outcome.best].x,
        })
        .collect();
    let waters_removed = overlapping_water_count(&protein, &best_glycans);
    let fitted = fitted_structure(&protein, &best_glycans)?;
    // candidate models: per site, best, alternatives and prior completions (others at their best)
    let mut models: Vec<(String, Vec<PlacedGlycan>)> = Vec::new();
    fn with<'a>(fits: &'a [SiteFit], k: usize, x: &'a [[f64; 3]]) -> Vec<PlacedGlycan<'a>> {
        fits.iter()
            .enumerate()
            .map(|(j, f)| PlacedGlycan {
                problem: &f.problem,
                site: &f.site,
                naming: &f.naming,
                x: if j == k {
                    x
                } else {
                    &f.outcome.basins[f.outcome.best].x
                },
            })
            .collect()
    }
    for (k, f) in fits.iter().enumerate() {
        let o = &f.outcome;
        let best = &o.basins[o.best];
        let site = f.site.label();
        models.push((
            format!("{site}: best fit (density objective + GlycoFlow marginal prior)"),
            with(&fits, k, &best.x),
        ));
        for &i in o.alternatives.iter().filter(|&&i| i != o.best).take(5) {
            let b = &o.basins[i];
            models.push((
                format!(
                    "{site}: density-ambiguous alternative, objective +{:.1}",
                    b.terms.total - best.terms.total
                ),
                with(&fits, k, &b.x),
            ));
        }
        let mut order: Vec<usize> = (0..o.completions.len()).collect();
        order.sort_by(|&a, &b| {
            o.completions[a]
                .terms
                .total
                .total_cmp(&o.completions[b].terms.total)
        });
        for &j in order.iter().take(5) {
            models.push((format!("{site}: prior-driven completion of unsupported residues (not fitted to density)"), with(&fits, k, &o.completions[j].x)));
        }
    }
    let candidates = candidates_pdb(&protein, &models)?;
    // validation of the fitted sites (structure checks + ReGlyco density score)
    let sigma = fits[0].sigma.selected;
    let site_ids: Vec<ResidueId> = fits.iter().map(|f| f.site.residue.clone()).collect();
    let validation_options = ValidationOptions {
        focus_sites: site_ids.clone(),
        ..ValidationOptions::default()
    };
    let score_options = DensityScoreOptions {
        sigma_angstrom: Some(sigma),
        periodic: input.map.is_full_unit_cell(),
        ..DensityScoreOptions::default()
    };
    let targets: Vec<DensityTarget> = site_ids
        .iter()
        .map(|s| DensityTarget {
            site: s.clone(),
            glycan_residues: Vec::new(),
        })
        .collect();
    let (validation, validation_error) = match DensityScorer::new(input.map.clone(), score_options)
        .and_then(|scorer| validate_with_density(&fitted, &validation_options, &scorer, &targets))
    {
        Ok(v) => (Some(v), None),
        Err(e) => (None, Some(e.to_string())),
    };
    let report = json!({
        "method": "GlycoFlow observation-guided generation + Adam refinement (Rust port of glycoflow/fitting/pipeline.py)",
        "model": input.model.dir,
        "device": input.model.device,
        "map": input.map.metadata().path,
        "map_sha256": input.map.metadata().sha256,
        "sites": fits.iter().map(|f| site_report(f, input)).collect::<Vec<_>>(),
        "validation": validation.as_ref().map(|v| json!({"valid": v.valid, "errors": v.errors.len(), "warnings": v.warnings.len()})),
        "validation_error": validation_error,
        "waters_removed": {"count": waters_removed, "cutoff_angstrom": crate::output::WATER_OVERLAP_ANGSTROM,
                           "note": "deposited waters overlapping the fitted glycan are dropped from fitted.pdb/candidates.pdb"},
        "wall_seconds": started.elapsed().as_secs_f64(),
        "peak_rss_mb": peak_rss_mb(),
    });
    Ok(WorkflowResult {
        fits,
        protein,
        fitted,
        candidates_pdb: candidates,
        report,
        validation,
        validation_error,
    })
}

/// Write `fitted.pdb`, `candidates.pdb`, `glycoflow-fit.json` and `validation.json`.
pub fn write_outputs(result: &WorkflowResult, dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|source| crate::error::FitError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    write_file(&dir.join("fitted.pdb"), result.fitted.to_pdb_string())?;
    write_file(&dir.join("candidates.pdb"), &result.candidates_pdb)?;
    write_file(
        &dir.join("glycoflow-fit.json"),
        serde_json::to_string_pretty(&result.report)? + "\n",
    )?;
    let validation = match &result.validation {
        Some(v) => serde_json::to_value(v)?,
        None => json!({"error": result.validation_error}),
    };
    write_file(
        &dir.join("validation.json"),
        serde_json::to_string_pretty(&validation)? + "\n",
    )?;
    Ok(())
}

/// The extend mode at a fitted site: what the fit builds ([`crate::infer::Gate`]: support test and
/// density gate) and the ensemble beyond it ([`crate::ensemble`]).
pub struct Extension {
    pub gate: crate::infer::Gate,
    /// map levels of the site (None: no usable levels, every supported residue is built)
    pub levels: Option<crate::infer::DensityLevels>,
    /// None when nothing is built or the whole glycan is built
    pub ensemble: Option<crate::ensemble::Ensemble>,
}

/// Extend a fit (`fit_one` of a glycan larger than its density): build what the map supports and
/// generate the ensemble beyond it.
pub fn extend_one(
    input: &WorkflowInput,
    fit: &SiteFit,
    options: &crate::ensemble::EnsembleOptions,
) -> Result<Extension> {
    let problem = &fit.problem;
    let env: Vec<V3> = fit.site.environment.iter().map(|a| a.position).collect();
    let levels = crate::infer::DensityLevels::new(input.map, problem, &env);
    let (statistical, root_gain) = crate::infer::statistical_support(
        problem,
        &fit.outcome,
        input.options.fit.support_base,
        input.options.fit.support_per_torsion,
    );
    let x = &fit.outcome.basins[fit.outcome.best].x;
    let gate = crate::infer::density_gate(
        problem,
        x,
        input.map,
        levels.as_ref(),
        &statistical,
        root_gain,
    );
    let sampler = Sampler::for_glycan(&input.model.net, &problem.glycan, &input.model.meta.vocab)?;
    let ensemble = crate::ensemble::extend(
        problem,
        &sampler,
        &fit.outcome,
        &gate,
        Some(input.map),
        levels.as_ref(),
        options,
    )?;
    Ok(Extension {
        gate,
        levels,
        ensemble,
    })
}

/// The `extend` entry of a site's report.
pub fn extension_report(e: &Extension) -> Value {
    json!({
        "built": e.gate.built,
        "weak": e.gate.weak,
        "density_fraction": e.gate.density_fraction,
        "root_gain": e.gate.root_gain,
        "density_gate": crate::infer::DENSITY_GATE,
        "ensemble": e.ensemble,
        "note": "the ensemble is GlycoFlow's account of the residues beyond the built ones (not fitted to density, not evidence for them)",
    })
}

/// Glycan-only models of an extension: the fit, then the medoid of every cluster of the ensemble
/// (largest first), each as (label, PDB text of `output::glycan_pdb`).
pub fn extension_models(fit: &SiteFit, e: &Extension) -> Result<Vec<(String, String)>> {
    let placed = |x: &[V3]| {
        crate::output::glycan_pdb(&[PlacedGlycan {
            problem: &fit.problem,
            site: &fit.site,
            naming: &fit.naming,
            x,
        }])
    };
    let best = &fit.outcome.basins[fit.outcome.best];
    let mut out = vec![(
        format!("fit; built: {}", e.gate.built.join(" ")),
        placed(&best.x)?,
    )];
    if let Some(ens) = &e.ensemble {
        for c in &ens.clusters {
            out.push((
                format!("ensemble beyond the built residues, cluster population {:.2} (not fitted to density)", c.population),
                placed(&ens.members[c.medoid])?,
            ));
        }
    }
    Ok(out)
}
