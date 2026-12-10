//! Batch refit of prepared PDB entries, deposit first, by the recipe of ReGlyco Fit
//! (`reglyco_glycoflow::fit::fit_site`, documented in `docs/fit.md`): every glycosylation site keeps
//! the glycan its depositor built, corrected and refitted from the deposited coordinates; the map
//! then says which of its residues it supports, and whether it holds more of the glycan.
//!
//! cargo run --release -p reglyco-glycoflow --features cuda --example pdbwide2 -- \
//!   <model dir> <manifest.jsonl> <output dir> <cpu|cuda> [seed] [members] [shard, e.g. 0/4]
//!
//! The manifest has one JSON line per entry (GlycoFlow `scripts/pdbwide/prepare.py`):
//! `{"entry", "method", "sites": [{"name", "site": "CHAIN:NUM", "pdb", "map", "host_class", "status"}]}`.
//!
//! This is the loop around the library function: it reads the manifest and the inputs of each
//! site, calls `fit_site`, and writes `results.jsonl` (one line per site) and per site
//! `<entry>/<name>.json` (the report: summary, stages, the `site_report` of the fit) and
//! `<entry>/<name>.pdb` (the glycan alone). Every option of the recipe has an environment
//! variable here (`PDBWIDE_*`, below); the defaults are the recipe of the database.
//!
//! `PDBWIDE_ONLY=a,b` fits those sites only. `PDBWIDE_MIN_FREE_GB=<gb>`: no site starts while the
//! machine has less memory available. `PDBWIDE_RECIPE=<label>` labels the rows (default `v2.1`).
//! `PDBWIDE_PRESET=standard|fast-safe` (default `standard`), `PDBWIDE_BATCH_MB`, `PDBWIDE_SD`,
//! `PDBWIDE_RING`, `PDBWIDE_CSTEPS`, `PDBWIDE_CLR`, `PDBWIDE_MARGIN`, `PDBWIDE_GUARD`,
//! `PDBWIDE_SHARE` (tuning), `PDBWIDE_DW`, `PDBWIDE_DW_STEPS`, `_BOND`, `_ANGLE`, `_RING` (the data
//! weight), `PDBWIDE_FLOOR_TOLERANCE`, `PDBWIDE_DEPOSIT_FLOOR[_FINAL]`, `PDBWIDE_POSE_GUARD`,
//! `PDBWIDE_ANOMER_TEST`, `PDBWIDE_ANOMER_MAX_RES_XRAY|_EM`, `PDBWIDE_ANOMER_MAX_RESIDUES`,
//! `PDBWIDE_GROW_COVALENT`, `PDBWIDE_LINK_STEPS`, `PDBWIDE_MODEL_LINK_ANGLE`,
//! `PDBWIDE_LINK_FROM_DEPOSIT`, and for the asparagine `PDBWIDE_ASN_LINK`, `_REACH`, `_MOVE`,
//! `_AMIDE_SD`, `_TRIALS_MOVED`, `_APART_MOVED`, `_FORCE`, `_RING` (refuse|hold|both|off),
//! `_RING_THETA`, `_FACE`, `_NEVER_WORSE` (negative: off), `_CHEMISTRY_HOLDS`: see `FitOptions`.
//!
//! `PDBWIDE_FINAL=1` (same arguments) scores final models in place of fitting: a site with a row of
//! the first pass and a `<entry>/<name>.final.json` beside its files (`FinalModel`: its glycan as a
//! later stage left it, such as the refinement against the diffraction data) gets a line in
//! `final.jsonl`, `<entry>/<name>.final.pdb` and `<entry>/<name>.final.report.json`, in the format
//! of the first pass: its decisions, and the numbers of the final coordinates. No search, no
//! refinement; the files of the first pass are left as they are.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::time::Instant;

use glycoflow_core::model::Precision;
use glysys::{BuildOptions, read_pdb};
use reglyco_density::DensityMap;
use reglyco_glycoflow::fit::{
    AsnRing, FinalModel, FitInput, FitOptions, KeepDeposit, Method, fit_site, parse_site,
};
use reglyco_glycoflow::{ComputeDevice, FitPreset, GlycoflowModel, PriorCache};
use serde_json::{Value, json};

type Error = Box<dyn std::error::Error>;

/// The label of the rows (`PDBWIDE_RECIPE`; the published run's `v2.1` by default).
fn recipe_label() -> String {
    std::env::var("PDBWIDE_RECIPE")
        .ok()
        .filter(|r| !r.is_empty())
        .unwrap_or_else(|| "v2.1".to_string())
}

/// The options of the recipe from the `PDBWIDE_*` variables.
fn options_from_env(seed: u64, members: usize) -> Result<FitOptions, Error> {
    let number = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
    let mut o = FitOptions {
        seed,
        members,
        label: Some(recipe_label()),
        ..FitOptions::default()
    };
    o.preset = match std::env::var("PDBWIDE_PRESET") {
        Ok(name) => {
            FitPreset::parse(&name).ok_or(format!("PDBWIDE_PRESET: unknown preset {name}"))?
        }
        Err(_) => FitPreset::Standard,
    };
    o.batch_memory_mb = number("PDBWIDE_BATCH_MB").filter(|mb| *mb > 0.0);
    o.tuning.sd = number("PDBWIDE_SD");
    o.tuning.ring = number("PDBWIDE_RING");
    o.tuning.cartesian_steps = number("PDBWIDE_CSTEPS").map(|s| s as usize);
    o.tuning.cartesian_lr = number("PDBWIDE_CLR");
    o.tuning.margin = number("PDBWIDE_MARGIN");
    o.tuning.known_guard = number("PDBWIDE_GUARD");
    o.tuning.known_share = number("PDBWIDE_SHARE");
    o.data_weight.max = number("PDBWIDE_DW");
    o.data_weight.steps = number("PDBWIDE_DW_STEPS").map(|s| s as usize);
    o.data_weight.bond_rmsd = number("PDBWIDE_DW_BOND");
    o.data_weight.one_three_rmsd = number("PDBWIDE_DW_ANGLE");
    o.data_weight.ring_rmsd = number("PDBWIDE_DW_RING");
    if let Some(v) = number("PDBWIDE_FLOOR_TOLERANCE") {
        o.floor.tolerance = v;
    }
    o.floor.enabled = number("PDBWIDE_DEPOSIT_FLOOR").map(|v| v != 0.0);
    o.floor.final_model = number("PDBWIDE_DEPOSIT_FLOOR_FINAL").is_some_and(|v| v != 0.0);
    o.pose_guard = number("PDBWIDE_POSE_GUARD").map(|v| v != 0.0);
    o.anomer.test = number("PDBWIDE_ANOMER_TEST").is_none_or(|v| v != 0.0);
    if let Some(v) = number("PDBWIDE_ANOMER_MAX_RES_XRAY") {
        o.anomer.max_resolution_xray = v;
    }
    if let Some(v) = number("PDBWIDE_ANOMER_MAX_RES_EM") {
        o.anomer.max_resolution_em = v;
    }
    if let Some(v) = number("PDBWIDE_ANOMER_MAX_RESIDUES") {
        o.anomer.max_residues = v as usize;
    }
    o.grow_covalent = number("PDBWIDE_GROW_COVALENT").is_some_and(|v| v != 0.0);
    if let Some(v) = number("PDBWIDE_LINK_STEPS") {
        o.link.steps = v as usize;
    }
    if let Some(v) = number("PDBWIDE_MODEL_LINK_ANGLE") {
        o.link.model_angle_tolerance = v;
    }
    o.link.from_deposit = number("PDBWIDE_LINK_FROM_DEPOSIT").is_none_or(|v| v != 0.0);
    o.asn.link = number("PDBWIDE_ASN_LINK").is_none_or(|f| f != 0.0);
    if let Some(v) = number("PDBWIDE_ASN_REACH") {
        o.asn.reach = v;
    }
    o.asn.move_glycan = number("PDBWIDE_ASN_MOVE").unwrap_or(1.0) != 0.0;
    if let Some(v) = number("PDBWIDE_ASN_AMIDE_SD") {
        o.asn.amide_sd = v;
    }
    if let Some(v) = number("PDBWIDE_ASN_TRIALS_MOVED") {
        o.asn.trials_moved = v as usize;
    }
    if let Some(v) = number("PDBWIDE_ASN_APART_MOVED") {
        o.asn.apart_moved = v;
    }
    o.asn.force = number("PDBWIDE_ASN_FORCE").is_some_and(|f| f != 0.0);
    if let Ok(name) = std::env::var("PDBWIDE_ASN_RING") {
        o.asn.ring = AsnRing::parse(&name).ok_or(format!("PDBWIDE_ASN_RING: {name}?"))?;
    }
    if let Some(v) = number("PDBWIDE_ASN_RING_THETA") {
        o.asn.ring_theta = v;
    }
    o.asn.face = number("PDBWIDE_ASN_FACE").is_none_or(|v| v != 0.0);
    if let Some(v) = number("PDBWIDE_ASN_NEVER_WORSE") {
        o.asn.never_worse = (v >= 0.0).then_some(v);
    }
    o.asn.chemistry_holds = !number("PDBWIDE_ASN_CHEMISTRY_HOLDS").is_some_and(|v| v == 0.0);
    // the rules of round 3 (off unless named)
    o.round3.keep_unsupported = number("PDBWIDE_KEEP_UNSUPPORTED").is_some_and(|v| v != 0.0);
    o.round3.coarse_map_resolution = number("PDBWIDE_COARSE_MAP");
    Ok(o)
}

/// A site list of round 3: the JSON file named by the environment variable `var`, an object keyed
/// by site name (the sites to keep as deposited, with the reason; the added residues a site may
/// not grow, as tree paths). A variable that is not set is an empty list.
fn site_list(var: &str) -> BTreeMap<String, Value> {
    std::env::var(var)
        .ok()
        .filter(|p| !p.is_empty())
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// The options of one site: the run's, with the round-3 lists (`PDBWIDE_KEEP_DEPOSIT`: {site: reason
/// or {"reason", "unconditional"}}, `PDBWIDE_GROW_VETO`: {site: [paths]}) read for the site.
fn options_for(
    options: &FitOptions,
    name: &str,
    keep: &BTreeMap<String, Value>,
    veto: &BTreeMap<String, Value>,
) -> FitOptions {
    let mut o = options.clone();
    if let Some(entry) = keep.get(name) {
        let reason = entry.as_str().or_else(|| entry["reason"].as_str());
        o.round3.keep_deposit = reason.map(|r| KeepDeposit {
            reason: r.to_string(),
            unconditional: entry["unconditional"] == true,
        });
    }
    if let Some(paths) = veto.get(name).and_then(Value::as_array) {
        o.round3.grow_veto = paths
            .iter()
            .filter_map(|p| p.as_str().map(str::to_string))
            .collect();
    }
    o
}

/// The final model of a site from the files of its first pass (`<name>.final.json`, `<name>.json`,
/// `<name>.pdb` in `dir`) and its row's result.
fn read_final(dir: &Path, name: &str, first: &Value) -> Result<FinalModel, Error> {
    let read = |file: String| -> Result<String, Error> {
        std::fs::read_to_string(dir.join(&file)).map_err(|e| format!("{file}: {e}").into())
    };
    let sidecar: Value = serde_json::from_str(&read(format!("{name}.final.json"))?)?;
    let report: Value = serde_json::from_str(&read(format!("{name}.json"))?)?;
    FinalModel::new(
        sidecar,
        report,
        first.clone(),
        &read(format!("{name}.pdb"))?,
    )
}

/// Refit one site; the summary line, and the files written under `dir`. With a final model, that
/// model takes the place of the fits, and the files are its own.
#[allow(clippy::too_many_arguments)]
fn run_site(
    model: &GlycoflowModel,
    method: &str,
    site: &Value,
    dir: &Path,
    options: &FitOptions,
    priors: &PriorCache,
    rescore: Option<&FinalModel>,
) -> Result<Value, Error> {
    let field = |k: &str| site[k].as_str().ok_or(format!("site has no {k}"));
    let (name, pdb) = (field("name")?, field("pdb")?);
    let build = BuildOptions {
        lone_residues: true,
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let structure = read_pdb(pdb, &build)?;
    let text = std::fs::read_to_string(pdb).ok();
    let map = DensityMap::open(field("map")?)?;
    let mut input = FitInput::new(
        &structure,
        text.as_deref(),
        &map,
        model,
        parse_site(field("site")?)?,
        name,
        // the manifest's own word for cryo-EM
        if method == "cryo-EM" {
            Method::CryoEm
        } else {
            Method::Xray
        },
    );
    input.priors = Some(priors.clone());
    input.host_class = site["host_class"].as_str();
    input.final_model = rescore;
    let result = fit_site(&input, options)?;
    std::fs::create_dir_all(dir)?;
    let (pdb_file, report_file) = if result.rescored {
        (
            format!("{name}.final.pdb"),
            format!("{name}.final.report.json"),
        )
    } else {
        (format!("{name}.pdb"), format!("{name}.json"))
    };
    std::fs::write(dir.join(pdb_file), &result.model_pdb)?;
    std::fs::write(dir.join(report_file), result.report.to_string())?;
    Ok(result.summary)
}

/// The lines of the files of `dir` named `<stem>*.jsonl`.
fn lines_of(dir: &Path, stem: &str) -> Result<Vec<Value>, Error> {
    let mut rows = Vec::new();
    for file in std::fs::read_dir(dir)? {
        let file = file?;
        let name = file.file_name().to_string_lossy().into_owned();
        if !(name.starts_with(stem) && name.ends_with(".jsonl")) {
            continue;
        }
        for line in std::fs::read_to_string(file.path())?.lines() {
            rows.extend(serde_json::from_str::<Value>(line).ok());
        }
    }
    Ok(rows)
}

/// With `PDBWIDE_MIN_FREE_GB=<gb>`, no site starts while the machine has less memory available (the
/// GPU of a DGX Spark shares it): the stream waits.
fn wait_for_memory() {
    let Some(min) = std::env::var("PDBWIDE_MIN_FREE_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    else {
        return;
    };
    let available = || -> Option<f64> {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = info
            .lines()
            .find(|l| l.starts_with("MemAvailable:"))?
            .split_whitespace()
            .nth(1)?
            .parse::<f64>()
            .ok()?;
        Some(kb / 1024.0 / 1024.0)
    };
    while available().is_some_and(|gb| gb < min) {
        std::thread::sleep(std::time::Duration::from_secs(10));
    }
}

fn main() -> Result<(), Error> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        return Err("usage: pdbwide2 <model> <manifest.jsonl> <output dir> <cpu|cuda> [seed] [members] [shard i/n]".into());
    }
    let device = if a[4] == "cuda" {
        ComputeDevice::Cuda
    } else {
        ComputeDevice::Cpu
    };
    let seed: u64 = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let members: usize = a.get(6).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let (shard, shards): (usize, usize) = match a.get(7).and_then(|s| s.split_once('/')) {
        Some((i, n)) => (i.parse()?, n.parse()?),
        None => (0, 1),
    };
    let only: Option<HashSet<String>> = std::env::var("PDBWIDE_ONLY")
        .ok()
        .map(|s| s.split(',').map(str::to_string).collect());
    let out = Path::new(&a[3]);
    std::fs::create_dir_all(out)?;
    // one results file per shard, so shards can run side by side
    // PDBWIDE_FINAL: score the final models of the sites that have one ([`Final`]), into final.jsonl
    let rescore = std::env::var("PDBWIDE_FINAL").is_ok_and(|v| v != "0" && !v.is_empty());
    let stem = if rescore { "final" } else { "results" };
    let results = out.join(if shards > 1 {
        format!("{stem}.{shard}.jsonl")
    } else {
        format!("{stem}.jsonl")
    });
    let mut done = HashSet::new();
    // the rows of the first pass by site; a final model is scored once, whatever the shard
    let mut first: BTreeMap<String, Value> = BTreeMap::new();
    if rescore {
        for row in lines_of(out, "results")? {
            if let (Some(name), "ok") = (row["name"].as_str(), row["status"].as_str().unwrap_or(""))
            {
                first.insert(name.to_string(), row.clone());
            }
        }
        for row in lines_of(out, "final")? {
            done.extend(row["name"].as_str().map(str::to_string));
        }
    }
    if let Ok(f) = std::fs::File::open(&results) {
        for line in std::io::BufReader::new(f).lines() {
            if let Ok(v) = serde_json::from_str::<Value>(&line?) {
                done.extend(v["name"].as_str().map(str::to_string));
            }
        }
    }
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&results)?;
    let options = options_from_env(seed, members)?;
    let (keep_lists, veto_lists) = (
        site_list("PDBWIDE_KEEP_DEPOSIT"),
        site_list("PDBWIDE_GROW_VETO"),
    );
    let model = GlycoflowModel::load(Path::new(&a[1]), device, Precision::F32)?;
    // sites repeat a few glycans; the samples of the free glycan are drawn once for each
    let priors = PriorCache::default();
    let manifest = std::io::BufReader::new(std::fs::File::open(&a[2])?);
    let (mut fitted, mut failed) = (0usize, 0usize);
    let start = Instant::now();
    for (k, line) in manifest.lines().enumerate() {
        let entry: Value = serde_json::from_str(&line?)?;
        if k % shards != shard {
            continue;
        }
        let id = entry["entry"].as_str().unwrap_or("unknown");
        let method = entry["method"].as_str().unwrap_or("");
        for site in entry["sites"].as_array().into_iter().flatten() {
            let Some(name) = site["name"].as_str() else {
                continue;
            };
            // sites the preparation could not make inputs for carry their reason in `status`
            if done.contains(name) || site["pdb"].is_null() || site["map"].is_null() {
                continue;
            }
            if only.as_ref().is_some_and(|o| !o.contains(name)) {
                continue;
            }
            let dir = out.join(id);
            let was = first.get(name);
            if rescore && (was.is_none() || !dir.join(format!("{name}.final.json")).exists()) {
                continue;
            }
            wait_for_memory();
            let t = Instant::now();
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let model_of = |row: &Value| read_final(&dir, name, &row["result"]);
                let rescore = was.map(model_of).transpose()?;
                run_site(
                    &model,
                    method,
                    site,
                    &dir,
                    &options_for(&options, name, &keep_lists, &veto_lists),
                    &priors,
                    rescore.as_ref(),
                )
            }))
            .unwrap_or_else(|_| Err("panic".into()))
            .map_err(|e| e.to_string());
            let mut row = json!({
                "name": name, "entry": id, "method": entry["method"], "site": site["site"],
                "host_class": site["host_class"], "seconds": t.elapsed().as_secs_f64(),
            });
            match outcome {
                Ok(mut summary) => {
                    fitted += 1;
                    // a rescored site keeps the time of its fit
                    if let Some(was) = was {
                        summary["final"]["seconds"] = row["seconds"].clone();
                        row["seconds"] = was["seconds"].clone();
                    }
                    row["status"] = "ok".into();
                    row["result"] = summary;
                }
                Err(e) => {
                    failed += 1;
                    row["status"] = "failed".into();
                    row["error"] = e.into();
                }
            }
            writeln!(log, "{row}")?;
            log.flush()?;
            eprintln!(
                "{name}: {} in {:.0} s ({fitted} fitted, {failed} failed, {:.0} s)",
                row["status"].as_str().unwrap_or(""),
                t.elapsed().as_secs_f64(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
