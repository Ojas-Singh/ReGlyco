//! Sample conformers of a glycan with a GlycoFlow-Tree model and write them as a multi-model PDB.
//!
//!     cargo run --release --example tree_sample -- --model DIR --sequence DGalpb1-4DGlcpNAcb1-OH --n 64 --seed 0 \
//!         [--populations [--m 8]] [--hydrogens] [--no-polish] [--polish-steps 300] [--relaxation legacy|shape] [--start 0 --count 64] [--raw coords.f32] [--no-flank] --out out.pdb
//!     cargo run --release --example tree_sample -- --model DIR --sequence ... --n 64 --bench
//!
//! `DIR` is a model directory written by `scripts/export_tree_rust.py` (glycoflow.safetensors, glycoflow.json,
//! residue_library.json, and flank_table.json if the model has the flanking-angle table of the template: it is used when
//! the file is there, unless `--no-flank` says otherwise). The relaxation is the shape-preserving one (v13) when `glycoflow.json` has it,
//! else the legacy one; `--relaxation` chooses. `--bench` prints the time per conformer of the network, the relaxation(s) and the hydrogens
//! (run with RAYON_NUM_THREADS=1 for single-thread numbers) and the memory of the process.

use std::path::PathBuf;
use std::time::Instant;

use glycoflow_core::pdb::{align_ensemble, core_atoms, write_pdb, PdbAtoms};
use glycoflow_core::tree::{
    hydrogens::place_hydrogens, PopulationOptions, RelaxMode, TreeModel, TreeOptions,
    FLANK_TABLE_FILE,
};
use glycoflow_core::ResidueLibrary;

fn arg(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

/// A figure of /proc/self/status in MB (Linux): "VmHWM:" is the peak resident memory, "VmRSS:" the resident memory now.
fn status_mb(key: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with(key)).map(str::to_string))
        .and_then(|l| {
            l.split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(arg(&args, "--model").ok_or("--model DIR")?);
    let seq = arg(&args, "--sequence").ok_or("--sequence GLYCAM")?;
    let n: usize = arg(&args, "--n").map_or(Ok(64), |v| v.parse())?;
    let seed: u64 = arg(&args, "--seed").map_or(Ok(0), |v| v.parse())?;
    let opts = TreeOptions {
        polish: !flag(&args, "--no-polish"),
        polish_steps: arg(&args, "--polish-steps").map_or(Ok(0), |v| v.parse())?,
        hydrogens: flag(&args, "--hydrogens"),
        start: arg(&args, "--start").map_or(Ok(0), |v| v.parse())?,
        count: arg(&args, "--count").map_or(Ok(0), |v| v.parse())?,
    };
    let t0 = Instant::now();
    let weights = std::fs::read(dir.join("glycoflow.safetensors"))?;
    let meta = std::fs::read_to_string(dir.join("glycoflow.json"))?;
    let lib = ResidueLibrary::from_json_slice(&std::fs::read(dir.join("residue_library.json"))?)?;
    let flank = if flag(&args, "--no-flank") {
        None
    } else {
        std::fs::read_to_string(dir.join(FLANK_TABLE_FILE)).ok()
    };
    let mut model = TreeModel::load_with_flank(&weights, &meta, flank.as_deref())?;
    match arg(&args, "--relaxation").as_deref() {
        Some("legacy") => model.set_relaxation(RelaxMode::Legacy)?,
        Some("shape") => model.set_relaxation(RelaxMode::Shape)?,
        Some(other) => return Err(format!("--relaxation legacy|shape, not {other}").into()),
        None => {}
    }
    drop(weights);
    eprintln!(
        "model loaded in {:.2} s ({} parameters, atom graph {}, relaxation {}, flanking-angle table {})",
        t0.elapsed().as_secs_f64(),
        model.n_parameters(),
        model.meta().config.atom_graph,
        match model.shape_relaxation() {
            Some(r) => format!("shape-preserving ({} steps)", r.steps),
            None => format!("legacy ({} steps)", model.meta().polish.steps),
        },
        match model.flank_table() {
            Some(t) => format!("in use: {} contexts", t.counts.iter().sum::<usize>()),
            None => "not used".to_string(),
        }
    );
    let built = lib.build(&seq, None)?;
    if flag(&args, "--bench") {
        return bench(&model, &built, n, seed);
    }
    let t1 = Instant::now();
    let g = model.prepare(&built)?;
    let ens = model.sample_prepared(&g, n, seed, &opts)?;
    if flag(&args, "--populations") {
        let m: i32 = arg(&args, "--m").map_or(Ok(8), |v| v.parse())?;
        let t_s = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let pops = model.populations(
            &g,
            &ens,
            &PopulationOptions {
                m,
                seed: seed + 1,
                ..Default::default()
            },
            None,
            None,
        )?;
        eprintln!(
            "sampling {} conformers {:.2} s; populations (m = {m}) {:.2} s",
            ens.count,
            t_s,
            t2.elapsed().as_secs_f64()
        );
        for lp in pops.linkages.iter().filter(|l| l.p.len() > 1) {
            println!(
                "linkage {} (sugar {} -> {}, {}, {} training glycans), {}:",
                lp.label,
                lp.child,
                lp.parent,
                lp.flag.as_str(),
                lp.support,
                lp.estimator
            );
            for (a, (p, se)) in lp
                .angles_deg
                .iter()
                .zip(lp.p.iter().zip(&lp.se))
                .filter(|(_, (p, _))| **p >= 0.01)
            {
                println!(
                    "  {:?}  p = {p:.3} +- {se:.3}",
                    a.iter().map(|v| v.round() as i64).collect::<Vec<_>>()
                );
            }
        }
        let sh = &pops.shape;
        println!(
            "shape basins: {}",
            sh.p.iter()
                .zip(&sh.dg_kcal)
                .map(|(p, d)| format!("{p:.3} (dG {d:.2})"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        for f in &pops.flags {
            println!("WARNING: {f}");
        }
        return Ok(());
    }
    eprintln!(
        "{} conformers of {} atoms ({} sugars) in {:.2} s",
        ens.count,
        ens.atoms.len(),
        g.tables.n_sugars,
        t1.elapsed().as_secs_f64()
    );
    if let Some(raw) = arg(&args, "--raw") {
        // the coordinates as little-endian f32, conformer after conformer, unaligned (for comparing builds)
        let bytes: Vec<u8> = ens
            .coords
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(raw, bytes)?;
    }
    let names: Vec<String> = ens
        .atoms
        .iter()
        .map(|&a| built.atom_names[a].clone())
        .collect();
    let res: Vec<String> = ens
        .atoms
        .iter()
        .map(|&a| built.res_names[a].clone())
        .collect();
    let ids: Vec<i64> = ens.atoms.iter().map(|&a| built.res_ids[a]).collect();
    let els: Vec<String> = ens
        .atoms
        .iter()
        .map(|&a| built.elements[a].clone())
        .collect();
    let models: Vec<Vec<[f32; 3]>> = (0..ens.count).map(|i| ens.conformer(i).to_vec()).collect();
    // superpose on the five residues nearest the reducing end, as the engine's other tools do
    let pos: std::collections::HashMap<usize, usize> =
        ens.atoms.iter().enumerate().map(|(k, &a)| (a, k)).collect();
    let core: Vec<usize> = core_atoms(&built.res_ids, &built.bonds, 5)
        .into_iter()
        .filter_map(|a| pos.get(&a).copied())
        .collect();
    let aligned = align_ensemble(&models, &core);
    let refs: Vec<&[[f32; 3]]> = aligned.iter().map(|m| m.as_slice()).collect();
    let pdb = write_pdb(
        &PdbAtoms {
            atom_names: &names,
            res_names: &res,
            res_ids: &ids,
            elements: &els,
        },
        &refs,
    );
    match arg(&args, "--out") {
        Some(out) => {
            std::fs::write(&out, pdb)?;
            eprintln!("wrote {out}");
        }
        None => print!("{pdb}"),
    }
    Ok(())
}

fn bench(
    model: &TreeModel,
    built: &glycoflow_core::BuiltGlycan,
    n: usize,
    seed: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let tp = Instant::now();
    let g = model.prepare(built)?;
    let t_prep = tp.elapsed().as_secs_f64() * 1000.0;
    let sugars = g.tables.n_sugars;
    let net = TreeOptions {
        polish: false,
        hydrogens: false,
        ..Default::default()
    };
    // restart the peak-memory counter (Linux): what follows is the memory of sampling on top of the loaded model
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let rss_model = status_mb("VmRSS:");
    // warm-up: a small run
    model.sample_prepared(&g, n.min(8), seed, &net)?;
    let t = Instant::now();
    let base = model.sample_prepared(&g, n, seed, &net)?;
    let t_net = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    // relaxation of the heavy atoms of those conformers, one at a time
    let all = model.sample_prepared(
        &g,
        n,
        seed,
        &TreeOptions {
            polish: false,
            hydrogens: true,
            ..Default::default()
        },
    )?;
    let mut y: Vec<Vec<[f32; 3]>> = (0..n).map(|i| all.conformer(i).to_vec()).collect();
    // the relaxations of the model: the legacy one (300 steps) and, when the model has it, the shape-preserving one (600 steps)
    let mut rel = Vec::new();
    for (mode, name) in [
        (RelaxMode::Legacy, "legacy"),
        (RelaxMode::Shape, "shape-preserving"),
    ] {
        if mode == RelaxMode::Shape && model.meta().relax.is_none() {
            continue;
        }
        let mut z = y.clone();
        let t = Instant::now();
        for c in z.iter_mut() {
            model.relax_as(&g, c, model.relax_steps(mode)?, mode)?;
        }
        rel.push(format!(
            "{name} {:.2} ms",
            t.elapsed().as_secs_f64() * 1000.0 / n as f64
        ));
        if mode == RelaxMode::Shape || model.meta().relax.is_none() {
            y = z;
        }
    }
    let t_rel = rel.join(", ");
    let t = Instant::now();
    for (i, c) in y.iter_mut().enumerate() {
        place_hydrogens(all.conformer(i), c, &g.h_frames);
    }
    let t_h = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
    println!(
        "{sugars} sugars, {} atoms ({} heavy): prepare (tables, encoder{}) {t_prep:.1} ms once; per conformer: network {t_net:.2} ms, relaxation {t_rel}, hydrogens {t_h:.3} ms; \
         memory: {:.0} MB with the model loaded, peak {:.0} MB while sampling {} conformers (loading itself peaks at about twice the model: the weights file and the packed copy)",
        g.tables.n_atoms,
        g.heavy.len(),
        if model.meta().config.atom_graph { " with the atom graph" } else { "" },
        rss_model,
        status_mb("VmHWM:"),
        base.count
    );
    Ok(())
}
