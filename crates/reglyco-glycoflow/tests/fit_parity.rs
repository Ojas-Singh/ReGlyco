//! Parity of `fit::fit_site` with the records of the batch runner that built the PDB-wide
//! database. Needs the licensed model and a fixture directory, so the test is ignored by default:
//!
//!   GLYCOFLOW_MODEL=<model dir> REGLYCO_FIT_FIXTURES=<dir with manifest.jsonl and expected.jsonl> \
//!   [REGLYCO_FIT_SITES=a,b] [REGLYCO_FIT_DEVICE=cpu|cuda] [REGLYCO_FIT_TOL=1e-4] \
//!   [REGLYCO_FIT_BATCH_MB=<PDBWIDE_BATCH_MB of the run that wrote expected.jsonl>] \
//!   cargo test --release -p reglyco-glycoflow --test fit_parity -- --ignored --nocapture
//!
//! `manifest.jsonl` is the runner's manifest; `expected.jsonl` holds the rows (`results.jsonl`
//! lines) that the runner of the database wrote for those sites on the same machine. Every
//! decision and verdict must be equal and every number within the tolerance.
//!
//! Use the CPU (the default) with a tight tolerance: it is deterministic, and the test then reproduces
//! the runner to the last digit. On a GPU the floats of a fit depend on the process (a test thread
//! against the runner's main thread, another build) and the search is chaotic, so a fit can end in
//! another basin; compare two runner builds on the GPU with `scripts/compare_runner_outputs.py`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use glycoflow_core::model::Precision;
use glysys::{BuildOptions, read_pdb};
use reglyco_density::DensityMap;
use reglyco_glycoflow::fit::{FitInput, FitOptions, Method, fit_site, parse_site};
use reglyco_glycoflow::{ComputeDevice, GlycoflowModel, PriorCache};
use serde_json::Value;

/// Keys that are not part of the comparison: timings, and what the unified engine adds.
const IGNORED: [&str; 6] = [
    "seconds",
    "fit_seconds",
    "recipe_version",
    "engine",
    "prior_seconds",
    "preparation_seconds",
];

fn differences(a: &Value, b: &Value, path: &str, tol: f64, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            for k in keys.into_iter().filter(|k| !IGNORED.contains(&k.as_str())) {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => differences(p, q, &format!("{path}/{k}"), tol, out),
                    (p, q) => out.push(format!("{path}/{k}: {p:?} vs {q:?}")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                differences(p, q, &format!("{path}[{i}]"), tol, out);
            }
        }
        (Value::Number(x), Value::Number(y)) => {
            let (p, q) = (
                x.as_f64().unwrap_or(f64::NAN),
                y.as_f64().unwrap_or(f64::NAN),
            );
            if (p - q).abs() > tol * 1.0f64.max(p.abs()).max(q.abs()) {
                out.push(format!("{path}: {p} vs {q}"));
            }
        }
        _ if a == b => {}
        _ => out.push(format!("{path}: {a} vs {b}")),
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL and REGLYCO_FIT_FIXTURES"]
fn fit_site_reproduces_the_runner_of_the_database() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let dir = PathBuf::from(var("REGLYCO_FIT_FIXTURES"));
    let tol: f64 = std::env::var("REGLYCO_FIT_TOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1e-4);
    let only: Option<Vec<String>> = std::env::var("REGLYCO_FIT_SITES")
        .ok()
        .map(|s| s.split(',').map(String::from).collect());
    let device = match std::env::var("REGLYCO_FIT_DEVICE").as_deref() {
        Ok("cuda") => ComputeDevice::Cuda,
        _ => ComputeDevice::Cpu,
    };
    let model =
        GlycoflowModel::load(Path::new(&var("GLYCOFLOW_MODEL")), device, Precision::F32).unwrap();
    let expected: HashMap<String, Value> = std::fs::read_to_string(dir.join("expected.jsonl"))
        .unwrap()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|r| r["status"] == "ok")
        .map(|r| (r["name"].as_str().unwrap().to_string(), r))
        .collect();
    let priors = PriorCache::default();
    let mut failures: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut checked = 0;
    for line in std::fs::read_to_string(dir.join("manifest.jsonl"))
        .unwrap()
        .lines()
    {
        let entry: Value = serde_json::from_str(line).unwrap();
        for site in entry["sites"].as_array().into_iter().flatten() {
            let name = site["name"].as_str().unwrap();
            if only.as_ref().is_some_and(|o| !o.iter().any(|n| n == name)) {
                continue;
            }
            let Some(want) = expected.get(name) else {
                continue;
            };
            let build = BuildOptions {
                lone_residues: true,
                add_water: false,
                add_ions: false,
                ..BuildOptions::default()
            };
            let pdb = site["pdb"].as_str().unwrap();
            let structure = read_pdb(pdb, &build).unwrap();
            let text = std::fs::read_to_string(pdb).ok();
            let map = DensityMap::open(site["map"].as_str().unwrap()).unwrap();
            let mut input = FitInput::new(
                &structure,
                text.as_deref(),
                &map,
                &model,
                parse_site(site["site"].as_str().unwrap()).unwrap(),
                name,
                if entry["method"] == "cryo-EM" {
                    Method::CryoEm
                } else {
                    Method::Xray
                },
            );
            input.priors = Some(priors.clone());
            input.host_class = site["host_class"].as_str();
            // the runner's default label for the rows of the database
            let options = FitOptions {
                label: Some("v2.1".into()),
                ..FitOptions::default()
            };
            let got = fit_site(&input, &options).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut out = Vec::new();
            differences(&want["result"], &got.summary, "", tol, &mut out);
            println!(
                "{name}: {}",
                if out.is_empty() {
                    "identical".to_string()
                } else {
                    format!("{} differences", out.len())
                }
            );
            if !out.is_empty() {
                failures.insert(name.to_string(), out);
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "no site was checked");
    for (name, out) in &failures {
        eprintln!("{name}:");
        for d in out.iter().take(60) {
            eprintln!("    {d}");
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checked} sites differ",
        failures.len()
    );
}
