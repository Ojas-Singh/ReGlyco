//! The flanking-angle table of the v9 template against its Python reference (`glycoflow/flank.py`).
//!
//! Fixtures come from `scripts/export_flank_fixtures.py` (23 glycans: high mannose, complex N-glycans with a bisecting
//! GlcNAc and core fucose, O-glycans, GAGs, sialic acids with one to three chain atoms, furanoses, every back-off level of the
//! table and a linkage with no usable context); the model directory is the v9 export (glycoflow.safetensors,
//! glycoflow.json, residue_library.json, flank_table.json). Run in release mode, with `--ignored`:
//!
//!     GLYCOFLOW_TREE_DIR=<model dir> GLYCOFLOW_FLANK_FIXTURES=<fixtures dir> \
//!       cargo test --release -p glycoflow-core --test tree_flank_parity -- --ignored --nocapture
//!
//! `GLYCOFLOW_FLANK_FIXTURES` defaults to `$GLYCOFLOW_TREE_DIR/flank_fixtures`. Bounds: the template after the table agrees
//! with Python to 1e-4 A (f32 against f32; against Python's float64 result to 1e-9 A with the same float32 input), the
//! context texts, levels and training-glycan counts are equal, and a replay of recorded draws on the flanked template gives
//! the mixture parameters to 1e-4 and the coordinates to 1e-3 A, the bounds of `tree_parity.rs`.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::path::PathBuf;

use glycoflow_core::builder::BuiltGlycan;
use glycoflow_core::tree::flank::{FlankPlan, FlankTable};
use glycoflow_core::tree::tables::TreeTables;
use glycoflow_core::tree::{TreeGlycan, TreeModel, KIND_ANGLE, KIND_PUCK, KIND_TORS};
use glycoflow_core::{Glycan, ResidueLibrary};
use safetensors::{Dtype, SafeTensors};

const IGNORE: &str =
    "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)";
const CASES: [&str; 23] = [
    "lacnac",
    "single",
    "core_man3",
    "man5",
    "man8",
    "bisect_fuc",
    "sialyl_biantennary",
    "sialyl_t",
    "core2",
    "gag_cs",
    "gag_hep",
    "polysia8",
    "polysia9",
    "araf4",
    "galf",
    "level_e",
    "level_a",
    "mixed_levels",
    "gnac16",
    "gnac16_nof",
    "sulfated",
    "sulfated_3s",
    "gal16",
];

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("GLYCOFLOW_TREE_DIR").expect(IGNORE))
}

fn fixtures() -> PathBuf {
    std::env::var("GLYCOFLOW_FLANK_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dir().join("flank_fixtures"))
}

struct Fixture {
    name: String,
    meta: HashMap<String, String>,
    arrays: HashMap<String, (Vec<usize>, Dtype, Vec<u8>)>,
}

impl Fixture {
    fn load(name: &str) -> Self {
        let path = fixtures().join(format!("{name}.safetensors"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (_, md) = SafeTensors::read_metadata(&bytes).unwrap();
        let meta = md.metadata().clone().unwrap_or_default();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let arrays = st
            .tensors()
            .into_iter()
            .map(|(k, v)| (k, (v.shape().to_vec(), v.dtype(), v.data().to_vec())))
            .collect();
        Self {
            name: name.to_string(),
            meta,
            arrays,
        }
    }
    fn get(&self, k: &str, dt: Dtype) -> &Vec<u8> {
        let (_, d, b) = self
            .arrays
            .get(k)
            .unwrap_or_else(|| panic!("{}: no array {k}", self.name));
        assert_eq!(*d, dt, "{k}");
        b
    }
    fn f32(&self, k: &str) -> Vec<f32> {
        self.get(k, Dtype::F32)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn f64(&self, k: &str) -> Vec<f64> {
        self.get(k, Dtype::F64)
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn i64(&self, k: &str) -> Vec<i64> {
        self.get(k, Dtype::I64)
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn p3(&self, k: &str) -> Vec<[f32; 3]> {
        self.f32(k)
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect()
    }
    fn p3_64(&self, k: &str) -> Vec<[f64; 3]> {
        self.f64(k)
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect()
    }
    fn usizes(&self, k: &str) -> Vec<usize> {
        self.i64(k).into_iter().map(|v| v as usize).collect()
    }
}

fn weights() -> &'static (Vec<u8>, String) {
    static W: std::sync::OnceLock<(Vec<u8>, String)> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        (
            std::fs::read(dir().join("glycoflow.safetensors")).expect("glycoflow.safetensors"),
            std::fs::read_to_string(dir().join("glycoflow.json")).expect("glycoflow.json"),
        )
    })
}

/// The model with the table file named by the fixture (`None`: the plain model).
fn model(table_file: Option<&str>) -> TreeModel {
    let (w, m) = weights();
    let table = table_file.map(|f| std::fs::read_to_string(fixtures().join(f)).unwrap());
    TreeModel::load_with_flank(w, m, table.as_deref()).unwrap()
}

fn library() -> &'static ResidueLibrary {
    static L: std::sync::OnceLock<ResidueLibrary> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        ResidueLibrary::from_json_slice(&std::fs::read(dir().join("residue_library.json")).unwrap())
            .unwrap()
    })
}

fn built(fx: &Fixture) -> BuiltGlycan {
    library().build(&fx.meta["sequence"], None).unwrap()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn max_dist(a: &[[f32; 3]], b: &[[f32; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| {
            (0..3)
                .map(|k| (p[k] as f64 - q[k] as f64).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0, f64::max)
}

fn max_dist64(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

fn order_of(rank: &[usize]) -> Vec<usize> {
    let mut order = vec![0; rank.len()];
    for (s, &r) in rank.iter().enumerate() {
        order[r] = s;
    }
    order
}

#[derive(serde::Deserialize)]
struct LinkMeta {
    sugar: usize,
    level: Option<String>,
    n_glycans: Option<u32>,
    n_chain: usize,
    parent_res: i64,
    child_res: i64,
    keys: Vec<String>,
    angles: Option<Vec<f64>>,
}

fn links_of(fx: &Fixture) -> Vec<LinkMeta> {
    serde_json::from_str(&fx.meta["links"]).unwrap()
}

fn table_of(fx: &Fixture) -> Option<&str> {
    Some(fx.meta["table_file"].as_str())
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn the_table_is_the_pickles() {
    // contexts per level of flank_table_train.pkl (859 training glycans, 5,063 linkages)
    let text = std::fs::read_to_string(fixtures().join("flank_table.json")).unwrap();
    let t = FlankTable::from_json_str(&text).unwrap();
    assert_eq!(t.counts, [1199, 808, 373, 208, 84, 12]);
    let info = t.info();
    assert_eq!(
        (info.version, info.n_train, info.n_instances),
        (
            if t.has_bridge_means() { 2 } else { 1 },
            Some(859),
            Some(5063)
        )
    );
    // the model directory's file is the fixtures' file
    let in_model = dir().join("flank_table.json");
    if in_model.exists() {
        // (the model directory's table also records the weights it was exported with, `source.weights_sha256`)
        let load = |p: std::path::PathBuf| -> serde_json::Value {
            let mut v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
            v["source"]
                .as_object_mut()
                .unwrap()
                .remove("weights_sha256");
            v
        };
        assert!(
            load(in_model) == load(fixtures().join("flank_table.json")),
            "the model directory's flank_table.json differs from the fixtures'"
        );
    }
    // the model reports the table
    let m = model(Some("flank_table.json"));
    let i = m.info();
    assert_eq!(i["flank_table"]["contexts"]["d"], 1199);
    assert_eq!(i["flank_table"]["n_train"], 859);
    assert!(model(None).info()["flank_table"].is_null());
    println!(
        "table: {} contexts {:?}, {} linkages of {} glycans",
        t.counts.iter().sum::<usize>(),
        t.counts,
        5063,
        859
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn template_after_the_table_matches_python() {
    let plain = model(None);
    let (mut worst, mut worst64, mut worst_plain, mut worst_bridge) = (0f64, 0f64, 0f64, 0f64);
    let mut levels = std::collections::BTreeMap::<String, usize>::new();
    for name in CASES {
        let fx = Fixture::load(name);
        let m = model(table_of(&fx));
        let b = built(&fx);
        let g = m.prepare(&b).unwrap();
        let fl = g.flank.as_ref().expect("a model with a table flanks");

        // the plain template is Python's
        let e_plain = max_dist(&fl.plain_template, &fx.p3("template_plain"));
        // the template after the table, f32 against f32
        let e = max_dist(&g.template, &fx.p3("template_flank"));
        // the same operations in float64 from the same float32 input
        let glycan = Glycan::from_builds(std::slice::from_ref(&b)).unwrap();
        let tables = TreeTables::new(&glycan, &m.meta().vocab).unwrap();
        let plan = FlankPlan::new(&glycan, &tables, m.flank_table().unwrap()).unwrap();
        let x64: Vec<[f64; 3]> = fx
            .p3("template_plain")
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        let e64 = max_dist64(&plan.apply(&tables, &x64), &fx.p3_64("template_flank_f64"));
        // v13: the bridge-angle means of the table (GlycoFlow's template; the tree samples its bridge angles)
        if fx.arrays.contains_key("template_bridge") {
            let e_bridge = max_dist(
                &plan
                    .apply_bridge_f32(&tables, &fx.p3("template_plain"))
                    .unwrap(),
                &fx.p3("template_bridge"),
            );
            assert!(
                e_bridge < 1e-4,
                "{name}: the template with the bridge means differs by {e_bridge}"
            );
            worst_bridge = worst_bridge.max(e_bridge as f64);
        }

        // linkages: sugar, level, training glycans, chain atoms, and the context texts of all six levels
        let meta = links_of(&fx);
        assert_eq!(fl.links.len(), meta.len(), "{name}: linkages");
        assert_eq!(
            fl.links.iter().map(|l| l.sugar).collect::<Vec<_>>(),
            fx.usizes("link_sugar"),
            "{name}: sugars"
        );
        for (l, p) in fl.links.iter().zip(&meta) {
            assert_eq!(l.sugar, p.sugar, "{name}");
            assert_eq!(
                l.level.map(String::from),
                p.level,
                "{name}: level of sugar {}",
                l.sugar
            );
            assert_eq!(
                l.n_glycans, p.n_glycans,
                "{name}: training glycans of sugar {}",
                l.sugar
            );
            assert_eq!(
                l.n_chain, p.n_chain,
                "{name}: chain atoms of sugar {}",
                l.sugar
            );
            let keys = l.keys.as_ref().unwrap_or_else(|| {
                panic!(
                    "{name}: no context for the linkage {}-{}",
                    p.parent_res, p.child_res
                )
            });
            assert_eq!(
                keys.to_vec(),
                p.keys,
                "{name}: context texts of sugar {}",
                l.sugar
            );
            match (&l.angles, &p.angles) {
                (Some(a), Some(b)) => assert_eq!(a, b, "{name}: angles"),
                (None, None) => {}
                _ => panic!("{name}: angles present on one side only"),
            }
            *levels
                .entry(l.level.map_or("none".into(), String::from))
                .or_default() += 1;
        }
        // the angles the table sets are the table's after it, and were not before (measured on the float64 operations)
        let before = plan.link_angles(&x64);
        let after_x = plan.apply(&tables, &x64);
        let after = plan.link_angles(&after_x);
        let (mut eb, mut ea, mut moved) = (0f64, 0f64, 0f64);
        for ((l, b), a) in fl.links.iter().zip(&before).zip(&after) {
            if let Some(t) = &l.angles {
                for k in 0..t.len() {
                    eb = eb.max((b[k] - t[k]).abs());
                    ea = ea.max((a[k] - t[k]).abs());
                }
                moved = moved.max(max_dist(&g.template, &fl.plain_template));
            } else {
                // a linkage without a context keeps its angles
                for k in 0..a.len() {
                    assert!((a[k] - b[k]).abs() < 1e-6, "{name}: unset angle moved");
                }
            }
        }
        println!("{name:20} flanking angles off the table by {eb:.2} deg before, {ea:.1e} deg after; template moved {moved:.2} A");
        assert!(
            ea < 1e-4,
            "{name}: angles after the table are {ea} deg from it"
        );
        if fl.n_set() > 0 {
            assert!(
                eb > 0.01 && moved > 0.01,
                "{name}: the table changed nothing"
            );
        }
        // the plain model samples from the plain template
        let gp = plain.prepare(&b).unwrap();
        assert!(gp.flank.is_none());
        assert_eq!(
            gp.template, fl.plain_template,
            "{name}: plain model's template"
        );

        println!(
            "{name:20} plain build {e_plain:.1e}  after the table {e:.2e} A (float64 reference {e64:.1e})  {} linkages, {} set",
            fl.links.len(),
            fl.n_set()
        );
        worst = worst.max(e);
        worst64 = worst64.max(e64);
        worst_plain = worst_plain.max(e_plain);
    }
    println!("linkages by level over the 23 glycans: {levels:?}");
    println!("worst: build {worst_plain:.2e} A, template {worst:.2e} A, float64 {worst64:.2e} A, with the bridge means {worst_bridge:.2e} A");
    for l in ["d", "c", "b", "a", "e", "f", "none"] {
        assert!(levels.contains_key(l), "no fixture linkage at level {l}");
    }
    assert!(
        worst_plain < 1e-4,
        "plain template differs from Python's: {worst_plain}"
    );
    assert!(
        worst < 1e-4,
        "template after the table differs from Python's: {worst}"
    );
    assert!(
        worst64 < 1e-9,
        "float64 operations differ from Python's: {worst64}"
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn a_glycan_without_a_usable_context_keeps_its_template() {
    let fx = Fixture::load("gnac16_nof");
    let m = model(table_of(&fx));
    let g = m.prepare(&built(&fx)).unwrap();
    let fl = g.flank.as_ref().unwrap();
    assert_eq!(fl.n_set(), 0);
    assert!(fl.links.iter().all(|l| l.level.is_none()));
    // nothing set, nothing moved (the restored slots are the input's: a rounding at most)
    let d = max_dist(&g.template, &fl.plain_template);
    println!("no usable context: template moved by {d:.1e} A");
    assert!(d < 1e-5);
    // and the single sugar (no linkage) is returned as it is
    let fx = Fixture::load("single");
    let g = model(table_of(&fx)).prepare(&built(&fx)).unwrap();
    assert!(g.flank.as_ref().unwrap().links.is_empty());
    assert_eq!(g.template, g.flank.as_ref().unwrap().plain_template);
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn the_table_changes_the_angles_and_keeps_the_slots() {
    let plain = model(None);
    for name in CASES {
        let fx = Fixture::load(name);
        let m = model(table_of(&fx));
        let b = built(&fx);
        let g = m.prepare(&b).unwrap();
        let gp = plain.prepare(&b).unwrap();
        let (r, v) = (g.tables.n_sugars, g.tables.n_slots);
        let (sv, sp) = (
            m.slot_values(&g, &g.template),
            m.slot_values(&g, &gp.template),
        );
        // every slot value of the plain template is kept (torsions wrapped)
        let mut worst = 0f32;
        for s in 0..r {
            for k in 0..v {
                let i = s * v + k;
                let mut d = (sv[i] - sp[i]).abs();
                if g.tables.slot_kind[i] == KIND_TORS {
                    d = d.min((std::f32::consts::TAU - d).abs());
                }
                if matches!(g.tables.slot_kind[i], KIND_TORS | KIND_ANGLE | KIND_PUCK) {
                    worst = worst.max(d);
                }
            }
        }
        // bond lengths are not touched
        let mut dl = 0f32;
        for &[a, c] in &b_bonds(&b) {
            let len = |t: &[[f32; 3]]| {
                (0..3)
                    .map(|k| (t[a][k] - t[c][k]).powi(2))
                    .sum::<f32>()
                    .sqrt()
            };
            dl = dl.max((len(&g.template) - len(&gp.template)).abs());
        }
        println!("{name:20} slots kept to {worst:.1e}, bond lengths to {dl:.1e} A");
        assert!(worst < 2e-4, "{name}: a slot value moved by {worst}");
        assert!(dl < 2e-4, "{name}: a bond length changed by {dl}");
        // the fixture's slot values of the flanked template
        let ev = max_abs(&g.template_vals, &fx.f32("template_values"));
        assert!(ev < 1e-4, "{name}: template slot values {ev}");
    }
}

fn b_bonds(b: &BuiltGlycan) -> Vec<[usize; 2]> {
    b.bonds.clone()
}

fn compare_logits(
    g: &TreeGlycan,
    m: usize,
    rec: &glycoflow_core::tree::Record,
    pc: &[f32],
    pr: &[f32],
) -> (f32, f32) {
    let t = &g.tables;
    let (r, v) = (t.n_sugars, t.n_slots);
    let b = rec.circ.len() / (r * v * 4 * m);
    let (mut ec, mut er) = (0f32, 0f32);
    for bi in 0..b {
        for s in 0..r {
            for k in 0..v {
                let idx = (bi * r + s) * v + k;
                match t.slot_kind[s * v + k] {
                    KIND_TORS => {
                        ec = ec.max(max_abs(
                            &rec.circ[idx * 4 * m..(idx + 1) * 4 * m],
                            &pc[idx * 4 * m..(idx + 1) * 4 * m],
                        ))
                    }
                    KIND_ANGLE | KIND_PUCK => {
                        er = er.max(max_abs(
                            &rec.real[idx * 3 * m..(idx + 1) * 3 * m],
                            &pr[idx * 3 * m..(idx + 1) * 3 * m],
                        ))
                    }
                    _ => {}
                }
            }
        }
    }
    (ec, er)
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn replay_on_the_flanked_template_matches_python() {
    let (mut worst, mut worst_x) = (0f32, 0f32);
    let mut tol = 1e-4;
    for name in CASES {
        let fx = Fixture::load(name);
        let m = model(table_of(&fx));
        // fp32 against fp32; the atom-graph networks have activations twice as large (see `tree_parity.rs`)
        tol = if m.meta().config.atom_graph {
            3e-4
        } else {
            1e-4
        };
        let mm = m.meta().config.mixtures;
        let g = m.prepare(&built(&fx)).unwrap();
        let order = order_of(&fx.usizes("rp_rank"));
        assert_eq!(order, g.tables.order, "{name}: placement order");
        let (rec, x) = m.replay(&g, &order, &fx.f32("rp_vals"));
        let (ec, er) = compare_logits(&g, mm, &rec, &fx.f32("rp_pc"), &fx.f32("rp_pr"));
        let ex = max_dist(&x, &fx.p3("rp_x")) as f32;
        println!("{name:20} replay with the table: max |dlogit| circular {ec:.2e} real {er:.2e}; final coordinates {ex:.2e} A");
        worst = worst.max(ec).max(er);
        worst_x = worst_x.max(ex);
    }
    assert!(worst < tol, "replay max logit error {worst}");
    assert!(worst_x < 1e-3, "replay max coordinate error {worst_x}");
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn sampling_with_the_table_is_deterministic_and_slice_independent() {
    let fx = Fixture::load("bisect_fuc");
    let m = model(Some("flank_table.json"));
    let b = built(&fx);
    let g = m.prepare(&b).unwrap();
    let opts = glycoflow_core::tree::TreeOptions::default();
    let all = m.sample_prepared(&g, 16, 3, &opts).unwrap();
    let again = m.sample_prepared(&g, 16, 3, &opts).unwrap();
    assert_eq!(all.coords, again.coords);
    let part = m
        .sample_prepared(
            &g,
            16,
            3,
            &glycoflow_core::tree::TreeOptions {
                start: 5,
                count: 7,
                ..opts
            },
        )
        .unwrap();
    for i in 0..7 {
        assert_eq!(part.conformer(i), all.conformer(5 + i));
    }
    // the table is in the samples: another model (no table) gives other conformers
    let gp = model(None).prepare(&b).unwrap();
    let plain = model(None).sample_prepared(&gp, 16, 3, &opts).unwrap();
    assert_ne!(plain.coords, all.coords);
}

/// Every linkage's level, chain atoms and training-glycan count against Python on a thousand glycans: the 1,001 glycans of the
/// v7 data set and 32 new ones (`fixtures/scan_levels.json`, written by the scan of `flank.flank_plan` over their GLYCAM
/// names; a glycan the Rust library cannot build is counted and skipped).
#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn levels_match_python_on_a_thousand_glycans() {
    let path = fixtures().join("scan_levels.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        println!("no {}: skipped", path.display());
        return;
    };
    let scan: std::collections::BTreeMap<
        String,
        Option<Vec<(Option<String>, usize, Option<u32>)>>,
    > = serde_json::from_str(&text).unwrap();
    let m = model(Some("flank_table.json"));
    let (mut links, mut skipped, mut checked) = (0usize, 0usize, 0usize);
    let mut levels = std::collections::BTreeMap::<String, usize>::new();
    for (seq, want) in &scan {
        let Some(want) = want else {
            skipped += 1;
            continue;
        };
        let b = match library().build(seq, None) {
            Ok(b) => b,
            Err(e) => {
                println!("{seq}: the Rust library cannot build it ({e})");
                skipped += 1;
                continue;
            }
        };
        let g = m.prepare(&b).unwrap_or_else(|e| panic!("{seq}: {e}"));
        let got: Vec<_> = g
            .flank
            .as_ref()
            .unwrap()
            .links
            .iter()
            .map(|l| (l.level.map(String::from), l.n_chain, l.n_glycans))
            .collect();
        assert_eq!(&got, want, "{seq}");
        for l in &got {
            *levels
                .entry(l.0.clone().unwrap_or_else(|| "none".into()))
                .or_default() += 1;
        }
        links += got.len();
        checked += 1;
    }
    println!("{checked} glycans, {links} linkages equal to Python's ({skipped} skipped); by level {levels:?}");
    assert!(checked > 1000);
}

/// The table costs one pass over the glycan's atoms per linkage when a glycan is prepared, once per glycan and not per conformer.
#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and GLYCOFLOW_FLANK_FIXTURES (scripts/export_flank_fixtures.py)"]
fn the_table_costs_little_to_prepare() {
    let m = model(Some("flank_table.json"));
    for name in ["lacnac", "bisect_fuc", "sialyl_biantennary"] {
        let b = built(&Fixture::load(name));
        let time = |flank: bool| {
            let t = std::time::Instant::now();
            for _ in 0..5 {
                m.prepare_with(&b, flank).unwrap();
            }
            t.elapsed().as_secs_f64() * 1e3 / 5.0
        };
        let (plain, with) = (time(false), time(true));
        println!(
            "{name:20} prepare {plain:.1} ms plain, {with:.1} ms with the table (+{:.2} ms)",
            with - plain
        );
        assert!(with - plain < 50.0);
    }
}
