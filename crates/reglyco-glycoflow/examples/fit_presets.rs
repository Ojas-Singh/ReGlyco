#![recursion_limit = "512"]
//! Paired benchmark of the fit presets (`FitPreset`): every site of a list, every seed, every preset,
//! the model loaded once; one JSON line per fit on stdout.
//!
//! cargo run --release -p reglyco-glycoflow --features cuda --example fit_presets -- \
//!   <model dir> <sites.tsv: name set pdb map CHAIN:NUM> <cpu|cuda> <seeds, e.g. 0,1> \
//!   <presets, e.g. standard,fast-safe> [shard, e.g. 0/2]
//!
//! The presets of a (site, seed) run one after the other, so their timings share a load window.
//! Every fit is also scored with the prior of the `standard` preset (512 samples x 16 Euler steps,
//! seed 1234) at the contact weight the basins are ranked at: `objective_ref` and `deposit.objective_ref` are on one
//! scale for every preset, whatever prior the fit itself used (`objective` is the fit's own).
//! Timing: `prep_s` (site, sigma calibration, templates), `prior_s` (the fit's prior), `fit_s`
//! (`fit_site`), `wall_s` (all of `workflow::run`, including validation and reports).
//! `BENCH_MIN_FREE_GB=<gb>` (default 50): no fit starts while the machine has less memory available.
//! `BENCH_WRITE=<dir>`: also write every fitted model as `<dir>/<name>_<preset>_s<seed>.pdb`.

use std::time::Instant;

use glycoflow_core::model::Precision;
use glycoflow_core::sampler::Sampler;
use glysys::{BuildOptions, ResidueId, read_pdb};
use reglyco_density::DensityMap;
use reglyco_glycoflow::cartesian::coordinate_objective;
use reglyco_glycoflow::pipeline::build_prior;
use reglyco_glycoflow::workflow::run;
use reglyco_glycoflow::{
    ComputeDevice, FitPreset, GlycoflowModel, PriorCache, PriorConfig, SiteRequest, WorkflowInput,
    WorkflowOptions,
};

fn available_gb() -> f64 {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    info.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<f64>().ok())
        .map_or(f64::INFINITY, |kb| kb / 1024.0 / 1024.0)
}

fn wait_for_memory(min_gb: f64) {
    let mut waited = false;
    while available_gb() < min_gb {
        if !waited {
            eprintln!(
                "waiting: {:.1} GB available, {min_gb} needed",
                available_gb()
            );
            waited = true;
        }
        std::thread::sleep(std::time::Duration::from_secs(10));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        return Err(
            "usage: fit_presets <model> <sites.tsv> <cpu|cuda> <seeds> <presets> [shard i/n]"
                .into(),
        );
    }
    let device = if a[3] == "cuda" {
        ComputeDevice::Cuda
    } else {
        ComputeDevice::Cpu
    };
    let model = GlycoflowModel::load(std::path::Path::new(&a[1]), device, Precision::F32)?;
    let seeds: Vec<u64> = a[4]
        .split(',')
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let presets: Vec<FitPreset> = a[5]
        .split(',')
        .map(|p| FitPreset::parse(p).ok_or(format!("unknown preset {p}")))
        .collect::<Result<_, _>>()?;
    let (shard, shards) = match a.get(6) {
        Some(s) => {
            let (i, n) = s.split_once('/').ok_or("shard must be i/n")?;
            (i.parse::<usize>()?, n.parse::<usize>()?)
        }
        None => (0, 1),
    };
    let min_gb: f64 = std::env::var("BENCH_MIN_FREE_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50.0);
    let lines: Vec<String> = std::fs::read_to_string(&a[2])?
        .lines()
        .map(String::from)
        .collect();
    for (k, line) in lines.iter().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 5 || k % shards != shard {
            continue;
        }
        // the reference prior's samples, shared by the fits of this site
        let reference = PriorCache::default();
        for &seed in &seeds {
            for &preset in &presets {
                wait_for_memory(min_gb);
                match run_fit(&model, &f, seed, preset, &reference) {
                    Ok(v) => println!("{v}"),
                    Err(e) => println!(
                        "{}",
                        serde_json::json!({"name": f[0], "set": f[1], "seed": seed,
                                           "preset": preset.name(), "error": e.to_string()})
                    ),
                }
            }
        }
    }
    Ok(())
}

fn run_fit(
    model: &GlycoflowModel,
    f: &[&str],
    seed: u64,
    preset: FitPreset,
    reference_cache: &PriorCache,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let (name, set, pdb, map, site) = (f[0], f[1], f[2], f[3], f[4]);
    let build = BuildOptions {
        lone_residues: true,
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let structure = read_pdb(pdb, &build)?;
    let text = std::fs::read_to_string(pdb).ok();
    let map = DensityMap::open(map)?;
    let (chain, number) = site.split_once(':').ok_or("site must be CHAIN:NUM")?;
    let residue = ResidueId {
        chain: chain.into(),
        number: number.parse()?,
        insertion_code: None,
    };
    let mut options = WorkflowOptions::with_preset(preset);
    options.fit.seed = seed;
    let fit_config = options.fit.clone();
    let prior_config = options.prior.clone();
    let input = WorkflowInput {
        structure: &structure,
        structure_text: text.as_deref(),
        map: &map,
        sites: vec![SiteRequest {
            residue,
            sequence: None,
        }],
        model,
        options,
    };
    let t0 = Instant::now();
    let mut result = run(&input)?;
    let wall = t0.elapsed().as_secs_f64();
    let valid = result.validation.as_ref().map(|v| v.valid);
    // BENCH_WRITE=<dir>: the fitted model of every fit, <dir>/<name>_<preset>_s<seed>.pdb
    if let Ok(dir) = std::env::var("BENCH_WRITE") {
        std::fs::create_dir_all(&dir)?;
        let path = std::path::Path::new(&dir).join(format!("{name}_{}_s{seed}.pdb", preset.name()));
        std::fs::write(path, result.fitted.to_pdb_string())?;
    }
    let fit = &mut result.fits[0];
    let best = fit.outcome.basins[fit.outcome.best].clone();
    let rec = fit.recovery.as_ref();
    // the common scale: the standard preset's prior at the ranking contact weight
    let t1 = Instant::now();
    let reference = PriorConfig {
        cache: Some(reference_cache.clone()),
        ..FitPreset::Standard.prior()
    };
    let sampler = Sampler::for_glycan(&model.net, &fit.problem.glycan, &model.meta.vocab)?;
    let problem = &mut fit.problem;
    if problem.n_torsions > 0 {
        problem.prior = Some(build_prior(problem, &sampler, &reference)?);
    }
    // the ranking weight of the Cartesian stage (an escalation raises it for the selected basin
    // only, and the basins are compared at this weight)
    let weight = fit_config.cartesian_clash_weight;
    problem.w_env = weight;
    problem.w_self = weight;
    let (terms_ref, _) = coordinate_objective(problem, &best.x, None);
    let deposit = fit.site.deposited.as_ref().map(|d| {
        let s = reglyco_glycoflow::evaluation::deposited_score(problem, d, &best.x);
        serde_json::json!({
            "objective_ref": s.terms.total, "loglik": s.terms.loglik, "e_env": s.terms.e_env,
            "e_self": s.terms.e_self, "e_prior": s.terms.e_prior,
            "matched_atoms": s.matched_atoms, "scored_atoms": s.scored_atoms,
            "complete": s.matched_atoms == s.scored_atoms,
        })
    });
    let rescore_s = t1.elapsed().as_secs_f64();
    let counters = &fit.outcome.counters;
    Ok(serde_json::json!({
        "name": name, "set": set, "site": site, "seed": seed, "preset": preset.name(),
        "threads": rayon::current_num_threads(),
        "n_atoms": problem.n_atoms, "n_torsions": problem.n_torsions, "resolution": fit.resolution,
        "wall_s": wall, "fit_s": fit.outcome.wall_seconds, "prep_s": fit.preparation_seconds,
        "prior_s": fit.prior_seconds, "rescore_s": rescore_s,
        "stages": counters.stages,
        "nfe": counters.network_evaluations, "prior_nfe": fit.prior_network_evaluations,
        "objective_grad_evals": counters.objective_gradient_evaluations,
        "objective_evals": counters.objective_evaluations,
        "objective": best.terms.total, "objective_ref": terms_ref.total,
        "loglik": best.terms.loglik, "partial_cc": best.terms.partial_cc,
        "e_env": best.terms.e_env, "e_self": best.terms.e_self, "e_prior_ref": terms_ref.e_prior,
        "e_restraint": best.e_restraint, "ranking_contact_weight": weight,
        "final_contact_weight": fit.outcome.final_contact_weight,
        "full_rmsd": rec.map(|r| r.full_rmsd), "core_rmsd": rec.map(|r| r.core_rmsd),
        "valid": valid, "n_basins": fit.outcome.basins.len(),
        "deposit": deposit,
        "peak_rss_mb": reglyco_glycoflow::workflow::peak_rss_mb(),
        "config": {"refine_steps": fit_config.refine_steps, "refine_lr": fit_config.refine_lr,
                   "polish_steps": fit_config.polish_steps, "steric_steps": fit_config.steric_steps,
                   "early_stop": fit_config.early_stop, "prior_samples": prior_config.n_samples,
                   "prior_steps": prior_config.steps},
    }))
}
