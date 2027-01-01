//! The v9 tree model against its Python reference (`glycoflow/tree.py`, `glycoflow/tree_deploy.py`).
//!
//! Fixtures and the model directory come from `scripts/export_tree_rust.py --fixtures` in the GlycoFlow worktree that
//! holds the tree model; point `GLYCOFLOW_TREE_DIR` at its `--out` directory (glycoflow.safetensors, glycoflow.json,
//! residue_library.json, fixtures/) and run with `--ignored`. Run in release mode: the network is 32 M parameters.
//!
//!     GLYCOFLOW_TREE_DIR=~/scratch/gf9rust cargo test --release -p glycoflow-core --test tree_parity -- --ignored --nocapture
//!
//! Bounds are for fp32 against fp32: tables and integer data must be equal; encoder outputs, pair features, slot values,
//! rebuilt coordinates and teacher-forced mixture parameters agree to 1e-4 (the achieved maxima are printed).
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use glycoflow_core::builder::BuiltGlycan;
use glycoflow_core::quality::Checker;
use glycoflow_core::tree::{
    hydrogens::{hydrogen_frames, place_hydrogens},
    relax::{
        relax, relax_energy, relax_shape, relax_shape_energy, relax_shape_gradient, rest_lengths,
        RelaxPairs,
    },
    RelaxMode, TreeModel, TreeOptions, KIND_ANGLE, KIND_PUCK, KIND_TORS,
};
use glycoflow_core::ResidueLibrary;
use safetensors::{Dtype, SafeTensors};

const IGNORE: &str =
    "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)";
/// The glycans of the fixture directory (the exporter's cases: ten for the v9 release, more for v13), sorted.
fn cases() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir().join("fixtures"))
        .expect("the fixtures directory")
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "safetensors")
                .then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    v.sort();
    assert!(!v.is_empty(), "no fixtures");
    v
}

/// A test of a v13 feature on a model directory exported without it (the v9 release, whose fixtures predate the feature) is skipped with a
/// message; with `GLYCOFLOW_REQUIRE_V13=1` it fails instead, so a v13 directory cannot pass by lacking its fixtures.
fn skip_unless_required(why: &str) {
    assert!(std::env::var("GLYCOFLOW_REQUIRE_V13").is_err(), "{why}");
    println!("SKIPPED: {why}");
}

fn dir() -> PathBuf {
    PathBuf::from(std::env::var("GLYCOFLOW_TREE_DIR").expect(IGNORE))
}

struct Fixture {
    name: String,
    meta: HashMap<String, String>,
    arrays: HashMap<String, (Vec<usize>, Dtype, Vec<u8>)>,
}

impl Fixture {
    fn load(name: &str) -> Self {
        Self::load_in("fixtures", name)
    }
    fn load_in(sub: &str, name: &str) -> Self {
        let path = dir().join(sub).join(format!("{name}.safetensors"));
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
    fn shape(&self, k: &str) -> Vec<usize> {
        self.arrays
            .get(k)
            .unwrap_or_else(|| panic!("{}: no array {k}", self.name))
            .0
            .clone()
    }
    fn f32(&self, k: &str) -> Vec<f32> {
        let (_, dt, b) = self
            .arrays
            .get(k)
            .unwrap_or_else(|| panic!("{}: no array {k}", self.name));
        assert_eq!(*dt, Dtype::F32, "{k}");
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn i64(&self, k: &str) -> Vec<i64> {
        let (_, dt, b) = self
            .arrays
            .get(k)
            .unwrap_or_else(|| panic!("{}: no array {k}", self.name));
        assert_eq!(*dt, Dtype::I64, "{k}");
        b.chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn u8(&self, k: &str) -> Vec<u8> {
        let (_, dt, b) = self
            .arrays
            .get(k)
            .unwrap_or_else(|| panic!("{}: no array {k}", self.name));
        assert_eq!(*dt, Dtype::U8, "{k}");
        b.clone()
    }
    fn p3(&self, k: &str) -> Vec<[f32; 3]> {
        self.f32(k)
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect()
    }
    fn usizes(&self, k: &str) -> Vec<usize> {
        self.i64(k).into_iter().map(|v| v as usize).collect()
    }
}

fn model() -> &'static TreeModel {
    static M: OnceLock<TreeModel> = OnceLock::new();
    M.get_or_init(|| {
        let w = std::fs::read(dir().join("glycoflow.safetensors")).expect("glycoflow.safetensors");
        let m = std::fs::read_to_string(dir().join("glycoflow.json")).expect("glycoflow.json");
        let mut model = TreeModel::load(&w, &m).unwrap();
        // the tests of this file compare the relaxation of the v9 release (`deploy.polish`); the shape-preserving relaxation of
        // v13 has its own tests (`tree_v13_parity.rs`)
        model.set_relaxation(RelaxMode::Legacy).unwrap();
        model
    })
}

fn library() -> &'static ResidueLibrary {
    static L: OnceLock<ResidueLibrary> = OnceLock::new();
    L.get_or_init(|| {
        ResidueLibrary::from_json_slice(&std::fs::read(dir().join("residue_library.json")).unwrap())
            .unwrap()
    })
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn max_dist(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
        })
        .fold(0.0, f32::max)
}

/// The fixture's sequence is stored under `sequence` in the metadata of the exporter.
fn built(fx: &Fixture) -> BuiltGlycan {
    library().build(&fx.meta["sequence"], None).unwrap()
}

fn order_of(rank: &[usize]) -> Vec<usize> {
    let mut order = vec![0; rank.len()];
    for (s, &r) in rank.iter().enumerate() {
        order[r] = s;
    }
    order
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn tables_match_python() {
    let m = model();
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let t = &g.tables;
        let (r, v, n) = (t.n_sugars, t.n_slots, t.n_atoms);
        assert_eq!(fx.shape("t_slot_kind"), vec![r, v], "{name}: R x V");
        let eq =
            |what: &str, got: Vec<i64>, key: &str| assert_eq!(got, fx.i64(key), "{name}: {what}");
        let i = |x: &[usize]| x.iter().map(|&v| v as i64).collect::<Vec<_>>();
        eq(
            "tokens",
            g.tokens.iter().flatten().map(|&v| v as i64).collect(),
            "tokens",
        );
        eq("sug", i(&t.sug), "t_sug");
        eq("parent", i(&t.parent), "t_parent");
        eq("depth", i(&t.depth), "t_depth");
        eq("nchild", i(&t.nchild), "t_nchild");
        eq(
            "link_tok",
            t.link_tok.iter().flatten().map(|&v| v as i64).collect(),
            "t_link_tok",
        );
        eq(
            "sdist",
            t.sdist.iter().map(|&v| v as i64).collect(),
            "t_sdist",
        );
        eq("rel", t.rel.iter().map(|&v| v as i64).collect(), "t_rel");
        eq("htors", i(&t.htors), "t_htors");
        eq(
            "slot_type",
            t.slot_type.iter().map(|&v| v as i64).collect(),
            "t_slot_type",
        );
        eq(
            "slot_kind",
            t.slot_kind.iter().map(|&v| v as i64).collect(),
            "t_slot_kind",
        );
        eq("slot_ref", i(&t.slot_ref), "t_slot_ref");
        eq(
            "slot_tok",
            t.slot_tok.iter().flatten().map(|&v| v as i64).collect(),
            "t_slot_tok",
        );
        eq(
            "ang_tri",
            t.ang_tri.iter().flatten().map(|&v| v as i64).collect(),
            "t_ang_tri",
        );
        eq("ang_slot", i(&t.ang_slot), "t_ang_slot");
        eq(
            "has_ang",
            t.has_ang.iter().map(|&v| v as i64).collect(),
            "t_has_ang",
        );
        eq("ring_n", i(&t.ring_n), "t_ring_n");
        let ang_tor: Vec<i64> = (0..r)
            .map(|s| {
                if t.has_ang[s] {
                    t.htors[t.ang_tor[s]] as i64
                } else {
                    0
                }
            })
            .collect();
        eq("ang_tor", ang_tor, "t_ang_tor");
        // rings, padded with 0 as the Python tables are, and their substituents
        let mut rings = vec![0i64; r * 6];
        let mut subs = vec![0u8; r * 6 * n];
        for (s, ring) in t.rings.iter().enumerate() {
            for (k, &a) in ring.atoms.iter().enumerate() {
                rings[s * 6 + k] = a as i64;
                for &b in &ring.substituents[k] {
                    subs[(s * 6 + k) * n + b] = 1;
                }
            }
        }
        eq("rings", rings, "t_rings");
        assert_eq!(subs, fx.u8("t_ring_subs"), "{name}: ring substituents");
        let ranks = fx.i64("t_ranks");
        assert_eq!(
            i(&t.rank),
            ranks[..r].to_vec(),
            "{name}: breadth-first ranks"
        );
        // template, quads, distal, topology
        let e_tpl = max_dist(&g.template, &fx.p3("template"));
        assert!(e_tpl < 1e-4, "{name}: template differs by {e_tpl}");
        let quads: Vec<i64> = g
            .glycan
            .topology
            .quads
            .iter()
            .flatten()
            .map(|&v| v as i64)
            .collect();
        assert_eq!(quads, fx.i64("quads"), "{name}: quads");
        assert_eq!(
            g.glycan.topology.topo_dist,
            fx.u8("topo"),
            "{name}: topological distances"
        );
        // v13: the tables of the atom graph
        if fx.arrays.contains_key("t_chir") {
            eq("chir", t.chir.iter().map(|&v| v as i64).collect(), "t_chir");
            eq(
                "link_atom",
                t.link_atom.iter().flatten().map(|&v| v as i64).collect(),
                "t_link_atom",
            );
            eq(
                "slot_atom",
                t.slot_atom.iter().flatten().map(|&v| v as i64).collect(),
                "t_slot_atom",
            );
            let ok: Vec<u8> = t.slot_atom_ok.iter().flatten().map(|&v| v as u8).collect();
            assert_eq!(ok, fx.u8("t_slot_atom_ok"), "{name}: slot_atom_ok");
        }
        println!(
            "{name:20} {n:4} atoms {r:3} sugars {v:2} slots {:3} torsions: tables equal",
            t.htors.len()
        );
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn encoder_matches_python() {
    let m = model();
    let mut worst = (0f32, 0f32, 0f32);
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let es = max_abs(&g.enc.s, &fx.f32("enc_s"));
        let ez = max_abs(&g.enc.z, &fx.f32("enc_z"));
        let ei = max_abs(&g.enc.slot_id, &fx.f32("enc_slot_id"));
        let scale = fx
            .f32("enc_s")
            .iter()
            .chain(fx.f32("enc_z").iter())
            .fold(0f32, |a, x| a.max(x.abs()));
        let eh = if fx.arrays.contains_key("enc_hg") {
            assert_eq!(
                g.enc.atom_states.len(),
                fx.f32("enc_hg").len(),
                "{name}: atom states"
            );
            max_abs(&g.enc.atom_states, &fx.f32("enc_hg"))
        } else {
            0.0
        };
        println!("{name:20} encoder max |ds| {es:.2e} |dz| {ez:.2e} |d slot_id| {ei:.2e} |d atom states| {eh:.2e} (max |value| {scale:.1})");
        worst = (worst.0.max(es), worst.1.max(ez), worst.2.max(ei.max(eh)));
    }
    assert!(
        worst.0 < 1e-4 && worst.1 < 1e-4 && worst.2 < 1e-4,
        "encoder max errors {worst:?}"
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn geometry_matches_python() {
    let m = model();
    let mut worst = (0f32, 0f32, 0f32, 0f32);
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let t = &g.tables;
        let (r, v, n) = (t.n_sugars, t.n_slots, t.n_atoms);
        let x = fx.p3("rp_x");
        let s = x.len() / n;
        // pair features and slot values of the sampled conformers
        let (geo, sv) = (fx.f32("geo"), fx.f32("geo_slot_values"));
        let gd = m.meta().constants.geo_dim;
        let (mut eg, mut es) = (0f32, 0f32);
        for k in 0..s {
            eg = eg.max(max_abs(
                &m.geo_features(&g, &x[k * n..(k + 1) * n]),
                &geo[k * r * r * gd..(k + 1) * r * r * gd],
            ));
            es = es.max(max_abs(
                &m.slot_values(&g, &x[k * n..(k + 1) * n]),
                &sv[k * r * v..(k + 1) * r * v],
            ));
        }
        // the template's own values, rebuilt coordinates from random values and from the sampled ones
        let etv = max_abs(&m.slot_values(&g, &g.template), &fx.f32("template_values"));
        let (rv, rx, r64) = (fx.f32("rb_vals"), fx.p3("rb_x"), fx.p3("rb_x_f64"));
        let (mut er, mut e64_rust, mut e64_py) = (0f32, 0f32, 0f32);
        for k in 0..s {
            let ours = m.rebuild(&g, &rv[k * r * v..(k + 1) * r * v]);
            er = er.max(max_dist(&ours, &rx[k * n..(k + 1) * n]));
            e64_rust = e64_rust.max(max_dist(&ours, &r64[k * n..(k + 1) * n]));
            e64_py = e64_py.max(max_dist(&rx[k * n..(k + 1) * n], &r64[k * n..(k + 1) * n]));
        }
        let (pv, px) = (fx.f32("rp_vals"), fx.p3("rb_x_sampled"));
        for k in 0..s {
            er = er.max(max_dist(
                &m.rebuild(&g, &pv[k * r * v..(k + 1) * r * v]),
                &px[k * n..(k + 1) * n],
            ));
        }
        println!(
            "{name:20} geo_features {eg:.2e}  slot_values {es:.2e} (template {etv:.2e})  rebuild {er:.2e} A \
             (against a float64 rebuild: rust {e64_rust:.1e}, python float32 {e64_py:.1e})"
        );
        worst = (
            worst.0.max(eg),
            worst.1.max(es.max(etv)),
            worst.2.max(er),
            0.0,
        );
    }
    assert!(worst.0 < 1e-4, "geo_features max error {}", worst.0);
    assert!(worst.1 < 1e-4, "slot_values max error {}", worst.1);
    assert!(worst.2 < 1e-3, "rebuild max error {}", worst.2);
}

/// Largest |difference| of the logits of the head each slot's kind uses, over `b` conformers.
fn compare_logits(
    g: &glycoflow_core::tree::TreeGlycan,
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
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn teacher_forced_matches_python() {
    let m = model();
    let mm = m.meta().config.mixtures;
    let mut worst = 0f32;
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let (x, vals) = (fx.p3("tf_x"), fx.f32("tf_vals"));
        for tag in ["bfs", "rand"] {
            let order = order_of(&fx.usizes(&format!("tf_rank_{tag}")));
            let rec = m.forward_given(&g, &order, &x, &vals);
            let (ec, er) = compare_logits(
                &g,
                mm,
                &rec,
                &fx.f32(&format!("tf_pc_{tag}")),
                &fx.f32(&format!("tf_pr_{tag}")),
            );
            println!(
                "{name:20} teacher forced ({tag:4}) max |dlogit| circular {ec:.2e} real {er:.2e}"
            );
            worst = worst.max(ec).max(er);
        }
    }
    assert!(
        worst < logit_tol(m),
        "teacher-forced max error {worst} (bound {})",
        logit_tol(m)
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn replay_matches_python() {
    let m = model();
    let mm = m.meta().config.mixtures;
    let (mut worst, mut worst_x) = (0f32, 0f32);
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let t = &g.tables;
        let order = order_of(&fx.usizes("rp_rank"));
        assert_eq!(order, t.order, "{name}: placement order");
        let (rec, x) = m.replay(&g, &order, &fx.f32("rp_vals"));
        let (ec, er) = compare_logits(&g, mm, &rec, &fx.f32("rp_pc"), &fx.f32("rp_pr"));
        let ex = max_dist(&x, &fx.p3("rp_x"));
        println!("{name:20} replay: max |dlogit| circular {ec:.2e} real {er:.2e}; final coordinates {ex:.2e} A");
        worst = worst.max(ec).max(er);
        worst_x = worst_x.max(ex);
    }
    assert!(
        worst < logit_tol(m),
        "replay max logit error {worst} (bound {})",
        logit_tol(m)
    );
    assert!(worst_x < 1e-3, "replay max coordinate error {worst_x}");
}

/// Bound on the difference of mixture logits (fp32 against fp32). The v9 networks agree to 1e-5; the v13 atom-graph networks have
/// activations twice as large (sugar tokens up to 48, logits up to 17) and agree to 1.5e-4 (9e-6 of the largest logit; Python on
/// the CPU against Python on the GPU differs by 2e-5 to 3e-5 on the same inputs).
fn logit_tol(m: &TreeModel) -> f32 {
    if m.meta().config.atom_graph {
        3e-4
    } else {
        1e-4
    }
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// (fraction of conformers with a far heavy pair below 2.2 A, mean number of such pairs per conformer)
fn severe(p: &RelaxPairs, x: &[[f32; 3]], nh: usize) -> (f32, f32) {
    let b = x.len() / nh;
    let (mut any, mut count) = (0usize, 0usize);
    for k in 0..b {
        let c = &x[k * nh..(k + 1) * nh];
        let n = p
            .distant
            .iter()
            .filter(|&&(i, j)| dist3(c[i as usize], c[j as usize]) < 2.2)
            .count();
        any += (n > 0) as usize;
        count += n;
    }
    (any as f32 / b as f32, count as f32 / b as f32)
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn relaxation_matches_python() {
    let m = model();
    let s = &m.meta().polish;
    // the exported settings are the validity check's, not a copy that could drift
    assert_eq!(s.vdw_margin, glycoflow_core::quality::TARGET as f32);
    assert_eq!((s.w_rep, s.steps, s.repel_bonds), (100.0, 300, 3));
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let nh = g.heavy.len();
        // the pair lists
        let local: Vec<i64> = g
            .pairs
            .local
            .iter()
            .flat_map(|&(i, j, _)| [i as i64, j as i64])
            .collect();
        let repel: Vec<i64> = g
            .pairs
            .repel
            .iter()
            .flat_map(|&(i, j, _)| [i as i64, j as i64])
            .collect();
        let distant: Vec<i64> = g
            .pairs
            .distant
            .iter()
            .flat_map(|&(i, j)| [i as i64, j as i64])
            .collect();
        assert_eq!(local, fx.i64("po_local"), "{name}: restrained pairs");
        assert_eq!(repel, fx.i64("po_repel"), "{name}: repelled pairs");
        assert_eq!(distant, fx.i64("po_distant"), "{name}: distant pairs");
        let floors: Vec<f32> = g.pairs.repel.iter().map(|p| p.2).collect();
        let e_floor = max_abs(&floors, &fx.f32("po_floor"));
        assert!(e_floor < 1e-6, "{name}: floors differ by {e_floor}");
        let w: Vec<f32> = g.pairs.local.iter().map(|p| p.2).collect();
        assert_eq!(w, fx.f32("po_w"), "{name}: weights");
        assert_eq!(g.heavy, fx.usizes("heavy_idx"), "{name}: heavy atoms");
        let xin = fx.p3("po_in");
        let sc = xin.len() / nh;
        let (e_in_py, e_out5_py, e_out_py) =
            (fx.f32("po_e_in"), fx.f32("po_e_out5"), fx.f32("po_e_out"));
        let (py_out5, py_out) = (fx.p3("po_out5"), fx.p3("po_out"));
        let (mut d5, mut e_rel_in, mut e_rel5) = (0f32, 0f32, 0f32);
        let (mut e_rs, mut e_ps) = (0f32, 0f32);
        let mut rust_out = Vec::new();
        for k in 0..sc {
            let x0 = &xin[k * nh..(k + 1) * nh];
            let d_ref = rest_lengths(&g.pairs, x0);
            e_rel_in = e_rel_in.max(
                (relax_energy(&g.pairs, &d_ref, x0, s) - e_in_py[k]).abs() / e_in_py[k].max(1e-3),
            );
            let mut y5 = x0.to_vec();
            relax(&g.pairs, &mut y5, 5, s);
            d5 = d5.max(max_dist(&y5, &py_out5[k * nh..(k + 1) * nh]));
            e_rel5 = e_rel5.max(
                (relax_energy(&g.pairs, &d_ref, &y5, s) - e_out5_py[k]).abs()
                    / e_out5_py[k].max(1e-3),
            );
            let mut y = x0.to_vec();
            relax(&g.pairs, &mut y, s.steps, s);
            e_rs += relax_energy(&g.pairs, &d_ref, &y, s);
            e_ps += e_out_py[k];
            rust_out.extend(y);
        }
        // severe clashes (heavy pairs four or more bonds apart below 2.2 A) on 128 conformers, relaxed by both
        let (sv_in, sv_out) = (fx.p3("sv_in"), fx.p3("sv_out"));
        let mut sv_rs = Vec::new();
        for k in 0..sv_in.len() / nh {
            let mut y = sv_in[k * nh..(k + 1) * nh].to_vec();
            relax(&g.pairs, &mut y, s.steps, s);
            sv_rs.extend(y);
        }
        let (si_py, so_py) = (severe(&g.pairs, &sv_in, nh), severe(&g.pairs, &sv_out, nh));
        let so_rs = severe(&g.pairs, &sv_rs, nh);
        let sev = fx.f32("sv_severe");
        assert!(
            (si_py.0 - sev[0]).abs() < 1e-6 && (so_py.0 - sev[2]).abs() < 1e-6,
            "{name}: severe counts agree with Python's"
        );
        let _ = (&xin, &py_out, &rust_out);
        println!(
            "{name:20} 5 steps: max |dx| {d5:.2e} A, energy rel {e_rel5:.1e} (input energy rel {e_rel_in:.1e}); \
             300 steps: energy rust {:.3e} python {:.3e} (mean per conformer); \
             clashes on 128 inputs (share of conformers with one / pairs per conformer) in {:.2}/{:.2} -> python {:.2}/{:.2} rust {:.2}/{:.2}",
            e_rs / sc as f32,
            e_ps / sc as f32,
            si_py.0,
            si_py.1,
            so_py.0,
            so_py.1,
            so_rs.0,
            so_rs.1
        );
        assert!(
            d5 < 1e-4,
            "{name}: 5 relaxation steps differ from Python by {d5} A"
        );
        assert!(e_rel_in < 1e-3, "{name}: energy of the input");
        assert!(
            so_rs.0 <= so_py.0 + 1e-6 && so_rs.1 <= so_py.1 + 0.05,
            "{name}: relaxation leaves more clashes than Python"
        );
    }
}

/// The crate's own validity check (`quality`), as the page sees a conformer: how many of 128 relaxed conformers it
/// rejects (a bond more than 0.2 A off, or a hard van der Waals contact), against the Python check on the Python
/// relaxation of the same inputs.
#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn relaxation_leaves_no_more_rejected_conformers_than_python() {
    let m = model();
    let s = &m.meta().polish;
    let (mut rust_total, mut py_total, mut count) = (0f32, 0f32, 0f32);
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let (n, nh) = (g.tables.n_atoms, g.heavy.len());
        let checker = Checker::new(&g.glycan.topology, &g.glycan.elements, &g.template);
        let rejected = |x: &[[f32; 3]]| -> f32 {
            let b = x.len() / n;
            (0..b)
                .filter(|&k| !checker.check(&x[k * n..(k + 1) * n]).valid())
                .count() as f32
                / b as f32
        };
        let x_in = fx.p3("sv_x");
        let b = x_in.len() / n;
        let py = fx.f32("sv_rejected"); // Python's check: unrelaxed, relaxed, relaxed with the hydrogens re-placed
                                        // the Python relaxation checked by the Rust checker (the two checkers agree)
        let py_out_h = fx.p3("sv_out_h");
        let (rej_in_rust_check, rej_py_rust_check) = (rejected(&x_in), rejected(&py_out_h));
        // the Rust relaxation of the same inputs, heavy atoms only and with the hydrogens put back
        let (mut out, mut out_h) = (Vec::new(), Vec::new());
        for k in 0..b {
            let mut y = x_in[k * n..(k + 1) * n].to_vec();
            m.relax(&g, &mut y, s.steps);
            out.extend_from_slice(&y);
            place_hydrogens(&x_in[k * n..(k + 1) * n], &mut y, &g.h_frames);
            out_h.extend(y);
        }
        let (rej_out, rej_out_h) = (rejected(&out), rejected(&out_h));
        let hard_py = fx.f32("sv_hard");
        println!(
            "{name:20} {nh:3} heavy atoms, {b} conformers, rejected by the validity check: unrelaxed {:.3} (rust check {rej_in_rust_check:.3}); \
             relaxed python {:.3} (rust check on it {rej_py_rust_check:.3}) rust {rej_out:.3}; with hydrogens re-placed python {:.3} rust {rej_out_h:.3}; \
             hard contacts in python's: {:.3} -> {:.3}",
            py[0], py[1], py[2], hard_py[0], hard_py[1]
        );
        assert!(
            (rej_in_rust_check - py[0]).abs() < 1e-6,
            "{name}: the checkers disagree on the unrelaxed conformers"
        );
        assert!(
            (rej_py_rust_check - py[2]).abs() < 1e-6,
            "{name}: the checkers disagree on Python's relaxed conformers"
        );
        // the hydrogens change no heavy atom, so the verdict is the same with them
        assert_eq!(
            rej_out, rej_out_h,
            "{name}: re-placing the hydrogens changed the verdict"
        );
        rust_total += rej_out_h * b as f32;
        py_total += py[2] * b as f32;
        count += b as f32;
        // Adam on a nearly flat energy is chaotic, so a conformer near the threshold may fall on either side: one
        // conformer of 128 of slack per glycan; the total over all glycans must not be higher than Python's
        assert!(
            rej_out <= py[1] + 1.0 / b as f32 + 1e-6,
            "{name}: rust rejects {rej_out}, python {}",
            py[1]
        );
    }
    println!(
        "all glycans: rejected {:.4} (rust) against {:.4} (python)",
        rust_total / count,
        py_total / count
    );
    assert!(
        rust_total <= py_total + 1e-6,
        "rust rejects more conformers than python overall"
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn hydrogens_match_python() {
    let m = model();
    let mut worst = 0f32;
    for name in cases() {
        let fx = Fixture::load(&name);
        let g = m.prepare(&built(&fx)).unwrap();
        let n = g.tables.n_atoms;
        let frames = hydrogen_frames(&g.glycan.elements, &g.glycan.bonds);
        let want: Vec<i64> = fx.i64("hy_frames");
        let got: Vec<i64> = frames
            .iter()
            .flat_map(|f| {
                f.iter()
                    .map(|&v| if v == usize::MAX { -1 } else { v as i64 })
            })
            .collect();
        assert_eq!(got, want, "{name}: hydrogen frames");
        let (xr, y, out) = (fx.p3("hy_xref"), fx.p3("hy_y"), fx.p3("hy_out"));
        let mut e = 0f32;
        for k in 0..xr.len() / n {
            let mut yy = y[k * n..(k + 1) * n].to_vec();
            place_hydrogens(&xr[k * n..(k + 1) * n], &mut yy, &frames);
            e = e.max(max_dist(&yy, &out[k * n..(k + 1) * n]));
        }
        println!(
            "{name:20} {} hydrogens re-placed: max |dx| {e:.2e} A",
            frames.len()
        );
        worst = worst.max(e);
    }
    assert!(worst < 1e-4, "hydrogen placement max error {worst}");
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn hydrogen_bonds_keep_their_length() {
    let m = model();
    for name in ["core_man3", "sialyl_biantennary", "araf4", "sulfated"] {
        let fx = Fixture::load(&name);
        let b = built(&fx);
        let g = m.prepare(&b).unwrap();
        let ens = m
            .sample_prepared(
                &g,
                24,
                5,
                &TreeOptions {
                    hydrogens: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(ens.atoms.len(), g.tables.n_atoms);
        let mut worst = 0f32;
        let mut n_xh = 0;
        for &[a, c] in &g.glycan.bonds {
            let (h, p) = if g.glycan.elements[a] == "H" {
                (a, c)
            } else if g.glycan.elements[c] == "H" {
                (c, a)
            } else {
                continue;
            };
            n_xh += 1;
            let want = dist3(g.template[h], g.template[p]);
            for k in 0..ens.count {
                let x = ens.conformer(k);
                worst = worst.max((dist3(x[h], x[p]) - want).abs());
            }
        }
        println!("{name:20} {n_xh} X-H bonds x {} conformers: largest deviation from the template {worst:.1e} A", ens.count);
        assert!(worst < 0.01, "{name}: an X-H bond changed by {worst}");
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn a_slice_of_a_run_is_that_slice_of_the_run() {
    let m = model();
    let fx = Fixture::load("core_man3");
    let b = built(&fx);
    let g = m.prepare(&b).unwrap();
    for hyd in [false, true] {
        let o = TreeOptions {
            hydrogens: hyd,
            polish_steps: 40,
            ..Default::default()
        };
        let whole = m.sample_prepared(&g, 40, 3, &o).unwrap();
        let mut pieces = Vec::new();
        for (start, count) in [(0usize, 7usize), (7, 20), (27, 13)] {
            let part = m
                .sample_prepared(
                    &g,
                    40,
                    3,
                    &TreeOptions {
                        start,
                        count,
                        ..o.clone()
                    },
                )
                .unwrap();
            pieces.extend(part.coords);
        }
        assert!(
            whole.coords == pieces,
            "slices differ from the whole run (hydrogens {hyd})"
        );
        let again = m.sample_prepared(&g, 40, 3, &o).unwrap();
        assert!(whole.coords == again.coords, "a run is not repeatable");
        let other = m.sample_prepared(&g, 40, 4, &o).unwrap();
        assert!(
            whole.coords != other.coords,
            "another seed gives the same run"
        );
    }
    println!("slices of a seeded run equal the run (bit for bit), with and without hydrogens");
}

/// Circular Wasserstein-1 distance between two samples of equal size (radians): the optimal transport on the circle,
/// `min_c integral |F - G - c|`, whose optimal shift is the length-weighted median of `F - G`.
fn circ_w1(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let tau = 2.0 * std::f64::consts::PI;
    let turn = |v: f32| ((v as f64 + std::f64::consts::PI).rem_euclid(tau)) / tau;
    let mut ev: Vec<(f64, i32)> = a
        .iter()
        .map(|&v| (turn(v), 1))
        .chain(b.iter().map(|&v| (turn(v), -1)))
        .collect();
    ev.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
    let mut pieces: Vec<(f64, f64)> = Vec::new(); // (length, F - G)
    let mut d = 0i32;
    for k in 0..ev.len() - 1 {
        d += ev[k].1;
        pieces.push((ev[k + 1].0 - ev[k].0, d as f64 / n));
    }
    pieces.push((1.0 - ev[ev.len() - 1].0 + ev[0].0, 0.0));
    let mut by_value = pieces.clone();
    by_value.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
    let (mut acc, mut c) = (0.0, 0.0);
    for (len, val) in &by_value {
        acc += len;
        if acc >= 0.5 {
            c = *val;
            break;
        }
    }
    pieces
        .iter()
        .map(|(len, val)| len * (val - c).abs())
        .sum::<f64>()
        * tau
}

fn lin_w1(a: &[f32], b: &[f32]) -> f64 {
    let (mut x, mut y) = (a.to_vec(), b.to_vec());
    x.sort_by(|p, q| p.partial_cmp(q).unwrap());
    y.sort_by(|p, q| p.partial_cmp(q).unwrap());
    x.iter()
        .zip(&y)
        .map(|(p, q)| (p - q).abs() as f64)
        .sum::<f64>()
        / x.len() as f64
}

/// Column `(sugar, slot)` of values [S, R, V].
fn column(vals: &[f32], s: usize, r: usize, v: usize, nv: usize, k: usize) -> Vec<f32> {
    let n = vals.len() / (r * nv);
    let _ = v;
    (0..n).map(|i| vals[(i * r + s) * nv + k]).collect()
}

/// Linkage state of a conformer set: (sector of phi, sector of psi) in thirds of the circle, nine populations.
fn linkage_states(vals: &[f32], s: usize, a: usize, b: usize, r: usize, nv: usize) -> [f64; 9] {
    let sector = |v: f32| {
        (((v as f64 + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI))
            / (2.0 * std::f64::consts::PI / 3.0))
            .floor() as usize
            % 3
    };
    let n = vals.len() / (r * nv);
    let mut p = [0f64; 9];
    for i in 0..n {
        p[3 * sector(vals[(i * r + s) * nv + a]) + sector(vals[(i * r + s) * nv + b])] +=
            1.0 / n as f64;
    }
    p
}

fn tv(p: &[f64; 9], q: &[f64; 9]) -> f64 {
    0.5 * p.iter().zip(q).map(|(a, b)| (a - b).abs()).sum::<f64>()
}

/// Mean over the slots of an ensemble comparison: (circular W1 of torsions in degrees, W1 of the angle and pucker values
/// in standard units, mean total variation of the linkage-state populations).
fn compare_ensembles(
    g: &glycoflow_core::tree::TreeGlycan,
    a: &[f32],
    b: &[f32],
) -> (f64, f64, f64) {
    let t = &g.tables;
    let (r, nv) = (t.n_sugars, t.n_slots);
    let (mut wt, mut nt, mut wr, mut nr) = (0.0, 0, 0.0, 0);
    for s in 0..r {
        for k in 0..nv {
            let (x, y) = (column(a, s, r, nv, nv, k), column(b, s, r, nv, nv, k));
            match t.slot_kind[s * nv + k] {
                KIND_TORS => {
                    wt += circ_w1(&x, &y).to_degrees();
                    nt += 1;
                }
                KIND_ANGLE | KIND_PUCK => {
                    wr += lin_w1(&x, &y);
                    nr += 1;
                }
                _ => {}
            }
        }
    }
    let (mut tvs, mut nl) = (0.0, 0);
    for s in 0..r {
        let links: Vec<usize> = (0..nv).filter(|&k| t.slot_type[s * nv + k] == 1).collect();
        if links.len() >= 2 {
            tvs += tv(
                &linkage_states(a, s, links[0], links[1], r, nv),
                &linkage_states(b, s, links[0], links[1], r, nv),
            );
            nl += 1;
        }
    }
    (
        wt / nt.max(1) as f64,
        wr / nr.max(1) as f64,
        tvs / nl.max(1) as f64,
    )
}

/// Slot values of every conformer of an all-atom ensemble.
fn values_of(
    m: &TreeModel,
    g: &glycoflow_core::tree::TreeGlycan,
    ens: &glycoflow_core::tree::TreeEnsemble,
) -> Vec<f32> {
    (0..ens.count)
        .flat_map(|i| m.slot_values(g, ens.conformer(i)))
        .collect()
}

fn mean_sd(x: &[f64]) -> (f64, f64) {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    (
        m,
        (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len().max(2) - 1) as f64).sqrt(),
    )
}

/// A 256-conformer Rust ensemble against 256-conformer Python ensembles, for the metrics of [`compare_ensembles`]. The
/// sampling noise of a comparison between two ensembles of 256 comes from the Rust model itself: eight independent
/// Rust ensembles give 28 pairs, and the Rust-Python comparisons (16 with the two Python ensembles) must not be
/// larger than those pairs are.
#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn ensemble_statistics_match_python() {
    let m = model();
    for name in cases() {
        let fx = Fixture::load(&name);
        if !fx.arrays.contains_key("ens_a_vals") {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        for polished in [false, true] {
            let tag = if polished { "pol_" } else { "" };
            let py = [
                fx.f32(&format!("ens_a_{tag}vals")),
                fx.f32(&format!("ens_b_{tag}vals")),
            ];
            let o = TreeOptions {
                polish: polished,
                hydrogens: true,
                ..Default::default()
            };
            let rust: Vec<Vec<f32>> = (0..8)
                .map(|k| values_of(m, &g, &m.sample_prepared(&g, 256, 100 + k, &o).unwrap()))
                .collect();
            let c = |x: &[f32], y: &[f32]| compare_ensembles(&g, x, y);
            let mut null = Vec::new();
            for i in 0..8 {
                for j in i + 1..8 {
                    null.push(c(&rust[i], &rust[j]));
                }
            }
            let cross: Vec<_> = rust
                .iter()
                .flat_map(|r| py.iter().map(move |p| (r, p)))
                .map(|(r, p)| c(r, p))
                .collect();
            let pp = c(&py[0], &py[1]);
            let pick = |v: &[(f64, f64, f64)], f: fn(&(f64, f64, f64)) -> f64| {
                v.iter().map(f).collect::<Vec<_>>()
            };
            let mut verdicts = Vec::new();
            for (what, f) in [
                (
                    "torsion W1 (deg)",
                    (|x: &(f64, f64, f64)| x.0) as fn(&(f64, f64, f64)) -> f64,
                ),
                ("angle/pucker W1 (std)", |x| x.1),
                ("linkage-state TV", |x| x.2),
            ] {
                let (nm, ns) = mean_sd(&pick(&null, f));
                let (cm, _) = mean_sd(&pick(&cross, f));
                println!(
                    "{name:10} {} {what:22} rust-python {cm:7.3} | rust-rust pairs {nm:7.3} +- {ns:.3} (max {:.3}) | python-python {:7.3}",
                    if polished { "polished  " } else { "unrelaxed " },
                    pick(&null, f).iter().cloned().fold(0.0, f64::max),
                    f(&pp)
                );
                verdicts.push((what, cm, nm, ns));
            }
            for (what, cm, nm, ns) in verdicts {
                assert!(
                    cm < nm + 2.0 * ns + 1e-9,
                    "{name}: {what}: rust-python {cm} against rust-rust {nm} +- {ns}"
                );
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------------------------
// v13: the shape-preserving relaxation (R5) against `glycoflow.tree.relax`
// -----------------------------------------------------------------------------------------------------------------

/// The model with its own relaxation (`RelaxMode::Auto`: the shape-preserving one when `glycoflow.json` has it).
fn model_shape() -> &'static TreeModel {
    static M: OnceLock<TreeModel> = OnceLock::new();
    M.get_or_init(|| {
        let w = std::fs::read(dir().join("glycoflow.safetensors")).expect("glycoflow.safetensors");
        let m = std::fs::read_to_string(dir().join("glycoflow.json")).expect("glycoflow.json");
        TreeModel::load(&w, &m).unwrap()
    })
}

fn has_shape(fx: &Fixture) -> bool {
    fx.arrays.contains_key("r5_local")
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn shape_pairs_match_python() {
    let m = model_shape();
    let mut checked = 0;
    for name in cases() {
        let fx = Fixture::load(&name);
        if !has_shape(&fx) {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        let Some(sp) = g.pairs.shape.as_ref() else {
            return skip_unless_required("the model has no shape-preserving settings");
        };
        let pairs = |v: &[(u32, u32, f32)]| -> Vec<i64> {
            v.iter()
                .flat_map(|&(i, j, _)| [i as i64, j as i64])
                .collect()
        };
        assert_eq!(
            pairs(&g.pairs.local),
            fx.i64("r5_local"),
            "{name}: restrained pairs"
        );
        assert_eq!(
            pairs(&sp.repel),
            fx.i64("r5_repel"),
            "{name}: repelled pairs"
        );
        let w: Vec<f32> = g.pairs.local.iter().map(|p| p.2).collect();
        assert_eq!(w, fx.f32("r5_w"), "{name}: weights");
        let floors: Vec<f32> = sp.repel.iter().map(|p| p.2).collect();
        let e_floor = max_abs(&floors, &fx.f32("r5_floor"));
        assert!(e_floor < 1e-6, "{name}: typed floors differ by {e_floor}");
        let well: Vec<i64> = sp
            .well
            .iter()
            .flat_map(|&(i, j)| [i as i64, j as i64])
            .collect();
        assert_eq!(well, fx.i64("r5_well"), "{name}: well pairs");
        let mut rings = Vec::new();
        for r in &sp.rings {
            for k in 0..6 {
                rings.push(r.get(k).map_or(-1, |&a| a as i64));
            }
        }
        assert_eq!(rings, fx.i64("r5_rings"), "{name}: rings");
        let changed = sp
            .repel
            .iter()
            .zip(&g.pairs.repel)
            .filter(|(a, b)| (a.2 - b.2).abs() > 1e-6)
            .count();
        println!(
            "{name:20} {} restrained, {} repelled ({changed} with a typed floor), {} well pairs, {} rings: equal",
            g.pairs.local.len(),
            sp.repel.len(),
            sp.well.len(),
            sp.rings.len()
        );
        checked += 1;
    }
    if checked == 0 {
        skip_unless_required(
            "no fixture has the shape-preserving relaxation (export with the v13 exporter)",
        );
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn shape_pairs_are_bound_to_their_settings() {
    let m = model_shape();
    let fx = Fixture::load("core_man3");
    let g = m.prepare(&built(&fx)).unwrap();
    let Some(r) = m.meta().relax.as_ref() else {
        return skip_unless_required("the model has no shape-preserving settings");
    };
    let mut x: Vec<[f32; 3]> = g.heavy.iter().map(|&a| g.template[a]).collect();
    assert!(relax_shape(&g.pairs, &mut x, 2, r).is_ok());
    // other contact settings need other pairs
    let mut other = r.clone();
    other.min_sep = 3;
    assert!(relax_shape(&g.pairs, &mut x, 2, &other).is_err());
    let mut other = r.clone();
    other.contact_floors.insert("CC".into(), 3.5);
    assert!(relax_shape(&g.pairs, &mut x, 2, &other).is_err());
    // the legacy pairs are for the legacy relaxation only
    let legacy = RelaxPairs::new(
        &g.glycan.topology,
        &g.glycan.res_ids,
        &g.glycan.elements,
        &g.heavy,
        &m.meta().polish,
    );
    assert!(relax_shape(&legacy, &mut x, 2, r).is_err());
    // a model without the shape-preserving settings refuses the mode
    assert!(
        model()
            .relax_as(&g, &mut g.template.clone(), 1, RelaxMode::Shape)
            .is_ok()
            == model().meta().relax.is_some()
    );
    // an exact number of steps: zero steps change nothing
    let before = x.clone();
    relax_shape(&g.pairs, &mut x, 0, r).unwrap();
    assert_eq!(x, before);
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn shape_relaxation_matches_python() {
    let m = model_shape();
    let Some(r) = m.meta().relax.as_ref() else {
        return skip_unless_required("the model has no shape-preserving settings");
    };
    assert_eq!((r.steps, r.w_cent, r.well), (600, 10.0, 2.0));
    let mut checked = 0;
    for name in cases() {
        let fx = Fixture::load(&name);
        if !has_shape(&fx) {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        let nh = g.heavy.len();
        let xin = fx.p3("po_in");
        let sc = xin.len() / nh;
        let (e_in_py, e_out5_py, e_out_py) =
            (fx.f32("r5_e_in"), fx.f32("r5_e_out5"), fx.f32("r5_e_out"));
        let (py_out5, py_out) = (fx.p3("r5_out5"), fx.p3("r5_out"));
        let (mut d5, mut e_rel_in, mut e_rel5) = (0f32, 0f32, 0f32);
        let (mut e_rs, mut e_ps) = (0f32, 0f32);
        let (mut dcent, mut dx_py) = (0f32, 0f32);
        let (mut n_off, mut n_atoms, mut dgrad) = (0usize, 0usize, 0f32);
        for k in 0..sc {
            let x0 = &xin[k * nh..(k + 1) * nh];
            e_rel_in = e_rel_in.max(
                (relax_shape_energy(&g.pairs, x0, x0, r).unwrap() - e_in_py[k]).abs()
                    / e_in_py[k].abs().max(1e-3),
            );
            let mut y5 = x0.to_vec();
            relax_shape(&g.pairs, &mut y5, 5, r).unwrap();
            // Adam turns a gradient that is zero in one implementation and 1e-9 in the other into a step of the full learning rate
            // for an atom that has no other force (its first step), so a few atoms may differ by up to 0.05 A after five steps:
            // the gradient of the objective, which does not have that sensitivity, is compared below
            let dk = (0..nh)
                .map(|a| dist3(y5[a], py_out5[k * nh + a]))
                .fold(0f32, f32::max);
            d5 = d5.max(dk);
            n_off += (dk > 1e-4) as usize; // conformers that diverged from Python's
            n_atoms += 1;
            if dk <= 1e-4 {
                e_rel5 = e_rel5.max(
                    (relax_shape_energy(&g.pairs, x0, &y5, r).unwrap() - e_out5_py[k]).abs()
                        / e_out5_py[k].abs().max(1e-3),
                );
            }
            // the analytic gradient against autograd, at the input, after 5 steps (Python's) and after 600 steps (Python's)
            for (key, at) in [
                ("r5_grad_in", x0),
                ("r5_grad_5", &py_out5[k * nh..(k + 1) * nh]),
                ("r5_grad_600", &py_out[k * nh..(k + 1) * nh]),
            ] {
                let want = fx.p3(key);
                let got = relax_shape_gradient(&g.pairs, x0, at, r).unwrap();
                let scale = want[k * nh..(k + 1) * nh]
                    .iter()
                    .flatten()
                    .fold(1.0f32, |m, v| m.max(v.abs()));
                for a in 0..nh {
                    for q in 0..3 {
                        dgrad = dgrad.max((got[a][q] - want[k * nh + a][q]).abs() / scale);
                    }
                }
            }
            let mut y = x0.to_vec();
            relax_shape(&g.pairs, &mut y, r.steps, r).unwrap(); // the setting's 600 steps
            let ek = relax_shape_energy(&g.pairs, x0, &y, r).unwrap();
            assert!(
                (ek - e_out_py[k]).abs() <= 0.05 * e_out_py[k].abs() + 0.05,
                "{name}: conformer {k} ends at objective {ek}, python at {}",
                e_out_py[k]
            );
            e_rs += ek;
            e_ps += e_out_py[k];
            // what the relaxation is for: the ring-centroid distances of the input are kept (Python's and Rust's output)
            let sp = g.pairs.shape.as_ref().unwrap();
            let cen = |z: &[[f32; 3]], ring: &[u32]| {
                let mut c = [0f32; 3];
                for &a in ring {
                    for q in 0..3 {
                        c[q] += z[a as usize][q] / ring.len() as f32;
                    }
                }
                c
            };
            let pyk = &py_out[k * nh..(k + 1) * nh];
            for i in 0..sp.rings.len() {
                for j in i + 1..sp.rings.len() {
                    let d0 = dist3(cen(x0, &sp.rings[i]), cen(x0, &sp.rings[j]));
                    if d0 < r.cent_max {
                        dcent = dcent
                            .max((dist3(cen(&y, &sp.rings[i]), cen(&y, &sp.rings[j])) - d0).abs());
                        dx_py = dx_py.max(
                            (dist3(cen(pyk, &sp.rings[i]), cen(pyk, &sp.rings[j])) - d0).abs(),
                        );
                    }
                }
            }
        }
        // severe clashes on 128 conformers, relaxed by both
        let (sv_in, sv_out) = (fx.p3("sv_in"), fx.p3("sv_out_r5"));
        let mut sv_rs = Vec::new();
        for k in 0..sv_in.len() / nh {
            let mut y = sv_in[k * nh..(k + 1) * nh].to_vec();
            relax_shape(&g.pairs, &mut y, r.steps, r).unwrap();
            sv_rs.extend(y);
        }
        let (si, so_py) = (severe(&g.pairs, &sv_in, nh), severe(&g.pairs, &sv_out, nh));
        let so_rs = severe(&g.pairs, &sv_rs, nh);
        println!(
            "{name:20} gradient max |d|/max|g| {dgrad:.1e}; 5 steps: max |dx| {d5:.2e} A ({n_off} of {n_atoms} conformers off by > 1e-4), energy rel {e_rel5:.1e} (input rel {e_rel_in:.1e}); 600 steps: energy rust {:.3e} python {:.3e}; \
             ring-centroid distances kept to {dcent:.3} A (python {dx_py:.3} A); clashes {:.2}/{:.2} -> python {:.2}/{:.2} rust {:.2}/{:.2}",
            e_rs / sc as f32,
            e_ps / sc as f32,
            si.0,
            si.1,
            so_py.0,
            so_py.1,
            so_rs.0,
            so_rs.1
        );
        assert!(
            dgrad < 2e-4,
            "{name}: the analytic gradient differs from autograd by {dgrad} (relative)"
        );
        assert!(
            d5 < 0.1,
            "{name}: 5 steps of the shape-preserving relaxation differ from Python by {d5} A"
        );
        assert!(
            n_off * 3 <= n_atoms * 2,
            "{name}: {n_off} of {n_atoms} conformers differ from Python after 5 steps"
        );
        assert!(e_rel_in < 1e-3, "{name}: objective of the input");
        assert!(e_rel5 < 1e-3, "{name}: objective after 5 steps");
        assert!(
            e_rs <= e_ps + 0.1 * e_ps.abs() + 0.05 * sc as f32,
            "{name}: the Rust relaxation ends at a higher objective than Python's ({e_rs} against {e_ps})"
        );
        assert!(
            so_rs.0 <= so_py.0 + 1e-6 && so_rs.1 <= so_py.1 + 0.05,
            "{name}: relaxation leaves more clashes than Python"
        );
        checked += 1;
    }
    if checked == 0 {
        skip_unless_required("no fixture has the shape-preserving relaxation");
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn shape_relaxation_leaves_no_more_rejected_conformers_than_python() {
    let m = model_shape();
    let Some(r) = m.meta().relax.as_ref() else {
        return skip_unless_required("the model has no shape-preserving settings");
    };
    let (mut rust_total, mut py_total, mut count) = (0f32, 0f32, 0f32);
    for name in cases() {
        let fx = Fixture::load(&name);
        if !has_shape(&fx) {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        let n = g.tables.n_atoms;
        let checker = Checker::new(&g.glycan.topology, &g.glycan.elements, &g.template);
        let rejected = |x: &[[f32; 3]]| -> f32 {
            let b = x.len() / n;
            (0..b)
                .filter(|&k| !checker.check(&x[k * n..(k + 1) * n]).valid())
                .count() as f32
                / b as f32
        };
        let x_in = fx.p3("sv_x");
        let b = x_in.len() / n;
        let py = fx.f32("sv_rejected_r5")[0];
        let mut out_h = Vec::new();
        for k in 0..b {
            let mut y = x_in[k * n..(k + 1) * n].to_vec();
            m.relax_as(&g, &mut y, r.steps, RelaxMode::Shape).unwrap();
            place_hydrogens(&x_in[k * n..(k + 1) * n], &mut y, &g.h_frames);
            out_h.extend(y);
        }
        let rej = rejected(&out_h);
        println!("{name:20} 600 steps R5, rejected by the validity check: python {py:.3} rust {rej:.3} (legacy 300 steps in python: {:.3})", fx.f32("sv_rejected")[2]);
        assert!(
            rej <= py + 2.0 / b as f32 + 1e-6,
            "{name}: rust rejects {rej}, python {py}"
        );
        rust_total += rej * b as f32;
        py_total += py * b as f32;
        count += b as f32;
        let _ = r;
    }
    println!(
        "all glycans: rejected {:.4} (rust) against {:.4} (python)",
        rust_total / count,
        py_total / count
    );
    assert!(
        rust_total <= py_total + 0.005 * count,
        "rust rejects more conformers than python overall"
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn shape_ensemble_statistics_match_python() {
    let m = model_shape();
    for name in cases() {
        let fx = Fixture::load(&name);
        if !fx.arrays.contains_key("ens_a_r5_vals") {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        let py = [fx.f32("ens_a_r5_vals"), fx.f32("ens_b_r5_vals")];
        let o = TreeOptions {
            hydrogens: true,
            ..Default::default()
        };
        let rust: Vec<Vec<f32>> = (0..8)
            .map(|k| values_of(m, &g, &m.sample_prepared(&g, 256, 100 + k, &o).unwrap()))
            .collect();
        let c = |x: &[f32], y: &[f32]| compare_ensembles(&g, x, y);
        let mut null = Vec::new();
        for i in 0..8 {
            for j in i + 1..8 {
                null.push(c(&rust[i], &rust[j]));
            }
        }
        let cross: Vec<_> = rust
            .iter()
            .flat_map(|r| py.iter().map(move |p| (r, p)))
            .map(|(r, p)| c(r, p))
            .collect();
        let pp = c(&py[0], &py[1]);
        let pick = |v: &[(f64, f64, f64)], f: fn(&(f64, f64, f64)) -> f64| {
            v.iter().map(f).collect::<Vec<_>>()
        };
        for (what, f) in [
            (
                "torsion W1 (deg)",
                (|x: &(f64, f64, f64)| x.0) as fn(&(f64, f64, f64)) -> f64,
            ),
            ("angle/pucker W1 (std)", |x| x.1),
            ("linkage-state TV", |x| x.2),
        ] {
            let (nm, ns) = mean_sd(&pick(&null, f));
            let (cm, _) = mean_sd(&pick(&cross, f));
            println!(
                "{name:10} R5 {what:22} rust-python {cm:7.3} | rust-rust pairs {nm:7.3} +- {ns:.3} (max {:.3}) | python-python {:7.3}",
                pick(&null, f).iter().cloned().fold(0.0, f64::max),
                f(&pp)
            );
            assert!(
                cm < nm + 2.0 * ns + 1e-9,
                "{name}: {what}: rust-python {cm} against rust-rust {nm} +- {ns}"
            );
        }
    }
}

// -----------------------------------------------------------------------------------------------------------------
// v13: the flanking-angle table with bridge means and the support counts
// -----------------------------------------------------------------------------------------------------------------

fn flank_table() -> Option<glycoflow_core::tree::FlankTable> {
    let text = std::fs::read_to_string(dir().join("flank_table.json")).ok()?;
    Some(glycoflow_core::tree::FlankTable::from_json_str(&text).unwrap())
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn flank_template_and_bridge_means_match_python() {
    let m = model();
    let Some(table) = flank_table() else {
        return skip_unless_required("no flank_table.json in the model directory");
    };
    assert!(
        table.has_bridge_means(),
        "the table has no bridge-angle means"
    );
    let mut checked = 0;
    for name in cases() {
        let fx = Fixture::load(&name);
        if !fx.arrays.contains_key("fl_flank") {
            continue;
        }
        let g = m.prepare_with(&built(&fx), false).unwrap();
        let plan = glycoflow_core::tree::FlankPlan::new(&g.glycan, &g.tables, &table).unwrap();
        let plain = g.template.clone();
        assert!(
            max_dist(&plain, &fx.p3("fl_plain")) < 1e-4,
            "{name}: the plain template"
        );
        let flank = plan.apply_f32(&g.tables, &plain);
        let e_flank = max_dist(&flank, &fx.p3("fl_flank"));
        let mut e_bridge = 0f32;
        if fx.arrays.contains_key("fl_bridge") {
            let bridge = plan.apply_bridge_f32(&g.tables, &plain).unwrap();
            e_bridge = max_dist(&bridge, &fx.p3("fl_bridge"));
            let moved = max_dist(&bridge, &flank);
            println!("{name:20} the bridge means move the template by up to {moved:.3} A beyond the flanking angles");
            assert!(
                e_bridge < 1e-4,
                "{name}: bridge-mean template differs by {e_bridge}"
            );
        }
        println!("{name:20} {} linkages set; template after the table: max |dx| {e_flank:.1e} A; with the bridge means {e_bridge:.1e} A", plan.n_set());
        assert!(
            e_flank < 1e-4,
            "{name}: flanked template differs by {e_flank}"
        );
        checked += 1;
    }
    if checked == 0 {
        skip_unless_required("no fixture has the flank-table template (export with --flank-table)");
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn support_counts_match_python() {
    let m = model();
    let Some(table) = flank_table() else {
        return skip_unless_required("no flank_table.json in the model directory");
    };
    let mut checked = 0;
    let (mut unseen, mut rare) = (0, 0);
    for name in cases() {
        let fx = Fixture::load(&name);
        if !fx.arrays.contains_key("su_count") {
            continue;
        }
        let g = m.prepare_with(&built(&fx), false).unwrap();
        let sup = glycoflow_core::tree::link_support(&g.glycan, &g.tables, &table);
        let got: Vec<i64> = sup.iter().map(|s| s.count).collect();
        assert_eq!(got, fx.i64("su_count"), "{name}: support counts");
        // labels and flags
        let want: serde_json::Value = serde_json::from_str(&fx.meta["support"]).unwrap();
        for (s, sp) in sup.iter().enumerate() {
            if sp.count == -2 {
                continue;
            }
            let w = &want[s.to_string()];
            assert_eq!(
                w[1].as_str().unwrap(),
                sp.label,
                "{name}: label of sugar {s}"
            );
            assert_eq!(
                w[2].as_str().unwrap(),
                sp.flag.as_str(),
                "{name}: flag of sugar {s}"
            );
            unseen += (sp.count == 0) as usize;
            rare += (sp.flag == glycoflow_core::tree::Support::Rare) as usize;
        }
        println!(
            "{name:20} support {:?}",
            sup.iter()
                .skip(1)
                .map(|s| (s.count, s.flag.as_str()))
                .collect::<Vec<_>>()
        );
        checked += 1;
    }
    println!("{unseen} linkages unseen, {rare} rare");
    if checked == 0 {
        skip_unless_required("no fixture has support counts (export with --flank-table)");
    }
}

// -----------------------------------------------------------------------------------------------------------------
// v13: log q of a draw
// -----------------------------------------------------------------------------------------------------------------

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn log_q_matches_python() {
    let m = model();
    let mut worst = 0f64;
    let mut checked = 0;
    for name in cases() {
        let fx = Fixture::load(&name);
        if !fx.arrays.contains_key("rp_logp") {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        let t = &g.tables;
        let (r, v) = (t.n_sugars, t.n_slots);
        let order = order_of(&fx.usizes("rp_rank"));
        let vals = fx.f32("rp_vals");
        let nll = m.slot_nll(&g, &order, &vals).unwrap();
        let (want, want_sugar) = (fx.f32("rp_logp"), fx.f32("rp_by_sugar"));
        let b = want.len();
        for k in 0..b {
            let got: f64 = -nll[k * r * v..(k + 1) * r * v].iter().sum::<f64>();
            let d = (got - want[k] as f64).abs();
            worst = worst.max(d / (want[k].abs() as f64).max(1.0));
            assert!(
                d < 5e-3 * (1.0 + want[k].abs() as f64 * 1e-2),
                "{name}: log q {got} against {}",
                want[k]
            );
            for s in 0..r {
                let gs: f64 = -nll[(k * r + s) * v..(k * r + s + 1) * v]
                    .iter()
                    .sum::<f64>();
                assert!(
                    (gs - want_sugar[k * r + s] as f64).abs() < 2e-3,
                    "{name}: log q of sugar {s}: {gs} against {}",
                    want_sugar[k * r + s]
                );
            }
        }
        println!(
            "{name:20} log q of {b} recorded draws: {:?} (python {:?})",
            (0..b)
                .map(|k| -nll[k * r * v..(k + 1) * r * v].iter().sum::<f64>())
                .collect::<Vec<_>>(),
            want
        );
        checked += 1;
    }
    println!("largest relative difference of log q {worst:.1e}");
    if checked == 0 {
        skip_unless_required("no fixture has log q (export with the v13 exporter)");
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn the_sampler_reports_the_log_q_of_its_draws() {
    let m = model();
    let fx = Fixture::load("core_man3");
    let g = m.prepare(&built(&fx)).unwrap();
    let ens = m
        .sample_prepared(
            &g,
            24,
            11,
            &TreeOptions {
                polish: false,
                ..Default::default()
            },
        )
        .unwrap();
    let nll = m.slot_nll(&g, &g.tables.order, &ens.values).unwrap();
    let (r, v) = (g.tables.n_sugars, g.tables.n_slots);
    for k in 0..ens.count {
        let again: f64 = -nll[k * r * v..(k + 1) * r * v].iter().sum::<f64>();
        assert!(
            (again - ens.log_q[k]).abs() < 2e-2,
            "conformer {k}: log q {} at sampling, {again} replayed",
            ens.log_q[k]
        );
    }
    let mean = ens.log_q.iter().sum::<f64>() / ens.count as f64;
    println!("24 draws of core_man3: mean log q {mean:.2}; sampling and replay agree");
    assert!(ens.log_q.iter().all(|x| x.is_finite()));
}

// -----------------------------------------------------------------------------------------------------------------
// v13: the global shape of ensembles, Rust against Python
// -----------------------------------------------------------------------------------------------------------------

/// Ring-centroid distances (all pairs of sugars, per conformer) and radius of gyration of the heavy atoms of conformers with every atom.
fn shape_features(
    g: &glycoflow_core::tree::TreeGlycan,
    ens: &glycoflow_core::tree::TreeEnsemble,
) -> (Vec<f32>, Vec<f32>) {
    let (mut cd, mut rg) = (Vec::new(), Vec::new());
    for i in 0..ens.count {
        let x = ens.conformer(i);
        let cen: Vec<[f32; 3]> = g
            .tables
            .rings
            .iter()
            .map(|r| {
                let mut c = [0f32; 3];
                for &a in &r.atoms {
                    for q in 0..3 {
                        c[q] += x[a][q] / r.atoms.len() as f32;
                    }
                }
                c
            })
            .collect();
        for a in 0..cen.len() {
            for b in a + 1..cen.len() {
                cd.push(dist3(cen[a], cen[b]));
            }
        }
        let nh = g.heavy.len() as f32;
        let mut mean = [0f32; 3];
        for &a in &g.heavy {
            for q in 0..3 {
                mean[q] += x[a][q] / nh;
            }
        }
        let s: f32 = g
            .heavy
            .iter()
            .map(|&a| {
                (0..3)
                    .map(|q| (x[a][q] - mean[q]) * (x[a][q] - mean[q]))
                    .sum::<f32>()
            })
            .sum();
        rg.push((s / nh).sqrt());
    }
    (cd, rg)
}

/// W1 between two equal-size samples of a scalar.
fn w1_scalar(a: &[f32], b: &[f32]) -> f64 {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    b.sort_by(|x, y| x.partial_cmp(y).unwrap());
    a.iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs() as f64)
        .sum::<f64>()
        / a.len() as f64
}

/// (mean over sugar pairs of the W1 of the ring-centroid distance, W1 of the radius of gyration), in A, of two ensembles.
fn shape_w1(np: usize, a: &(Vec<f32>, Vec<f32>), b: &(Vec<f32>, Vec<f32>)) -> (f64, f64) {
    let n = a.1.len();
    assert_eq!((a.0.len(), b.0.len(), b.1.len()), (n * np, n * np, n));
    let cd = (0..np)
        .map(|p| {
            let col = |v: &Vec<f32>| (0..n).map(|i| v[i * np + p]).collect::<Vec<f32>>();
            w1_scalar(&col(&a.0), &col(&b.0))
        })
        .sum::<f64>()
        / np.max(1) as f64;
    (cd, w1_scalar(&a.1, &b.1))
}

fn ensemble_shape_against_python(m: &TreeModel, key: &str, what: &str) {
    let mut checked = 0;
    for name in cases() {
        let fx = Fixture::load(&name);
        if !fx.arrays.contains_key(&format!("ens_a_{key}_cd")) {
            continue;
        }
        let g = m.prepare(&built(&fx)).unwrap();
        let ns = g.tables.n_sugars;
        let np = ns * (ns - 1) / 2;
        let py: Vec<(Vec<f32>, Vec<f32>)> = ["a", "b"]
            .iter()
            .map(|t| {
                (
                    fx.f32(&format!("ens_{t}_{key}_cd")),
                    fx.f32(&format!("ens_{t}_{key}_rg")),
                )
            })
            .collect();
        let o = TreeOptions {
            hydrogens: true,
            ..Default::default()
        };
        let rust: Vec<(Vec<f32>, Vec<f32>)> = (0..8)
            .map(|k| shape_features(&g, &m.sample_prepared(&g, 256, 100 + k, &o).unwrap()))
            .collect();
        let mut null = Vec::new();
        for i in 0..8 {
            for j in i + 1..8 {
                null.push(shape_w1(np, &rust[i], &rust[j]));
            }
        }
        let cross: Vec<(f64, f64)> = rust
            .iter()
            .flat_map(|r| py.iter().map(move |p| (r, p)))
            .map(|(r, p)| shape_w1(np, r, p))
            .collect();
        let pp = shape_w1(np, &py[0], &py[1]);
        for (label, f) in [
            (
                "ring-centroid distance W1 (A)",
                (|x: &(f64, f64)| x.0) as fn(&(f64, f64)) -> f64,
            ),
            ("radius of gyration W1 (A)", |x| x.1),
        ] {
            let nv: Vec<f64> = null.iter().map(f).collect();
            let (nm, nsd) = mean_sd(&nv);
            let (cm, _) = mean_sd(&cross.iter().map(f).collect::<Vec<_>>());
            println!(
                "{name:12} {what} {label:30} rust-python {cm:7.4} | rust-rust pairs {nm:7.4} +- {nsd:.4} (max {:.4}) | python-python {:7.4}",
                nv.iter().cloned().fold(0.0, f64::max),
                f(&pp)
            );
            assert!(
                cm < nm + 2.0 * nsd + 1e-9,
                "{name}: {label}: rust-python {cm} against rust-rust {nm} +- {nsd}"
            );
        }
        checked += 1;
    }
    if checked == 0 {
        skip_unless_required(&format!(
            "no fixture has the shape features of {what} ensembles"
        ));
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn legacy_ensemble_shape_matches_python() {
    ensemble_shape_against_python(model(), "pol", "legacy relaxation");
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR (the output of scripts/export_tree_rust.py --fixtures)"]
fn shape_ensemble_shape_matches_python() {
    ensemble_shape_against_python(model_shape(), "r5", "R5 relaxation");
}

// -----------------------------------------------------------------------------------------------------------------
// v13: populations (`glycoflow_core::tree::populations`), against `glycoflow/tree/basins.py`
// -----------------------------------------------------------------------------------------------------------------

fn pop_cases() -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir().join("pop_fixtures")) else {
        return Vec::new();
    };
    let mut v: Vec<String> = rd
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "safetensors")
                .then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    v.sort();
    v
}

fn draws_of(
    g: &glycoflow_core::tree::TreeGlycan,
    vals: Vec<f32>,
) -> glycoflow_core::tree::TreeEnsemble {
    let (r, v) = (g.tables.n_sugars, g.tables.n_slots);
    glycoflow_core::tree::TreeEnsemble {
        start: 0,
        count: vals.len() / (r * v),
        atoms: Vec::new(),
        coords: Vec::new(),
        values: vals,
        slot_nll: Vec::new(),
        log_q: Vec::new(),
        n_sugars: r,
        n_slots: v,
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_TREE_DIR and pop_fixtures (scripts/tree/export_rust_pop.py)"]
fn populations_match_python() {
    use glycoflow_core::tree::{LinkagePartition, PopulationOptions};
    let m = model();
    let table = flank_table();
    let mut model_f = None;
    if let Some(t) = table {
        // a model with the table (support counts)
        let w = std::fs::read(dir().join("glycoflow.safetensors")).unwrap();
        let meta = std::fs::read_to_string(dir().join("glycoflow.json")).unwrap();
        let mut mm = TreeModel::load(&w, &meta).unwrap();
        mm.set_flank_table(Some(t));
        mm.set_relaxation(RelaxMode::Legacy).unwrap();
        model_f = Some(mm);
    }
    let m_pop = model_f.as_ref().unwrap_or(m);
    let mut checked = 0;
    let (mut worst_c, mut worst_rb0, mut worst_rb8, mut worst_cnt) = (0f64, 0f64, 0f64, 0f64);
    for name in pop_cases() {
        let fx = Fixture::load_in("pop_fixtures", &name);
        let g = m_pop.prepare_with(&built(&fx), false).unwrap();
        let vals = fx.f32("pop_vals");
        let n = vals.len() / (g.tables.n_sugars * g.tables.n_slots);
        assert_eq!(
            g.tables.order,
            order_of(&fx.usizes("pop_rank")),
            "{name}: placement order"
        );
        // the partition: centres equal to Python's
        let part = LinkagePartition::from_values(&g, &vals);
        let want: serde_json::Value = serde_json::from_str(&fx.meta["linkages"]).unwrap();
        let sugars: Vec<usize> = want["sugars"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(part.sugars, sugars, "{name}: linkage sugars");
        for l in 0..part.sugars.len() {
            for j in 0..part.centres[l].len() {
                let py: Vec<f64> = {
                    let (shape, dt, b) = &fx.arrays[&format!("pop_centres_{l}_{j}")];
                    assert_eq!(*dt, Dtype::F64);
                    let _ = shape;
                    b.chunks_exact(8)
                        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                };
                assert_eq!(
                    part.centres[l][j].len(),
                    py.len(),
                    "{name}: cells of torsion {j} of linkage {l}"
                );
                for (a, b) in part.centres[l][j].iter().zip(&py) {
                    worst_c = worst_c.max((a - b).abs());
                }
            }
        }
        let f64s = |k: &str| -> Vec<f64> {
            let (_, dt, b) = &fx.arrays[k];
            assert_eq!(*dt, Dtype::F64, "{k}");
            b.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        // RB over the last torsion (deterministic), nested RB (statistics), counting
        let rb0 = m_pop.state_masses(&g, &vals, &part, 0, 1).unwrap();
        let rb8 = m_pop.state_masses(&g, &vals, &part, 8, 5).unwrap();
        let states = part.states(&g, &vals);
        for l in 0..part.sugars.len() {
            let k = part.n_states()[l];
            let py0 = f64s(&format!("pop_rb0_{l}"));
            let (py8m, py8s) = (
                f64s(&format!("pop_rb8_mean_{l}")),
                f64s(&format!("pop_rb8_sd_{l}")),
            );
            let cnt = f64s(&format!("pop_cnt_{l}"));
            for i in 0..n {
                for c in 0..k {
                    worst_rb0 = worst_rb0.max((rb0[l][i][c] - py0[i * k + c]).abs());
                }
            }
            for c in 0..k {
                let mean = |rows: &Vec<Vec<f64>>| rows.iter().map(|r| r[c]).sum::<f64>() / n as f64;
                let c_rust = states.iter().filter(|st| st[l] == c).count() as f64 / n as f64;
                worst_cnt = worst_cnt.max((c_rust - cnt[c]).abs());
                // nested RB: both are estimates of the same probability from the same draws with different re-draws: the means
                // differ by sampling noise of the re-draws only (se of one is sd / sqrt(n); two independent re-draw sets)
                let se = py8s[c].max(1e-12) / (n as f64).sqrt();
                let d = (mean(&rb8[l]) - py8m[c]).abs();
                assert!(
                    d < 6.0 * se * 1.5 + 2e-3,
                    "{name} linkage {l} state {c}: nested RB mean {} against python {} (se {se})",
                    mean(&rb8[l]),
                    py8m[c]
                );
                worst_rb8 = worst_rb8.max(d / se.max(1e-6));
            }
        }
        // the whole analysis through the API
        let ens = draws_of(&g, vals.clone());
        let pops = m_pop
            .populations(
                &g,
                &ens,
                &PopulationOptions {
                    seed: 7,
                    ..Default::default()
                },
                None,
                None,
            )
            .unwrap();
        for lp in &pops.linkages {
            let s: f64 = lp.p.iter().sum();
            assert!(
                (s - 1.0).abs() < 1e-3,
                "{name}: the state probabilities of a linkage add up to {s}"
            );
            assert!(
                lp.lo
                    .iter()
                    .zip(&lp.p)
                    .zip(&lp.hi)
                    .all(|((l, p), h)| l <= p && p <= h),
                "{name}: intervals around the estimates"
            );
        }
        // shape basins: the same ring-centroid distances as Python; the k-means populations (sorted) are those of Python's, up to the
        // clustering's random seeding (a different, equally valid local optimum may split a continuum differently)
        let feats = f64s("pop_shape_feats");
        let np = feats.len() / n;
        let rust_feats: Vec<f64> = (0..n)
            .flat_map(|i| {
                let x = m_pop.rebuild(
                    &g,
                    &vals[i * g.tables.n_sugars * g.tables.n_slots
                        ..(i + 1) * g.tables.n_sugars * g.tables.n_slots],
                );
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
                for a in 0..cen.len() {
                    for b in a + 1..cen.len() {
                        d.push(
                            (0..3)
                                .map(|q| (cen[a][q] - cen[b][q]).powi(2))
                                .sum::<f64>()
                                .sqrt(),
                        );
                    }
                }
                d
            })
            .collect();
        assert_eq!(rust_feats.len(), feats.len());
        let dfeat = rust_feats
            .iter()
            .zip(&feats)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            dfeat < 2e-3,
            "{name}: ring-centroid distances differ by {dfeat} A"
        );
        let mut psort = pops.shape.p.clone();
        psort.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let py_p = f64s("pop_shape_p");
        println!(
            "{name:12} {} linkages (states {:?}); centres max |d| {worst_c:.1e}; RB-last vs python {worst_rb0:.1e}; counting {worst_cnt:.1e}; nested RB within {worst_rb8:.1} se; ring distances {dfeat:.1e} A; shape basins rust {:?} python {:?}; flags {}",
            part.sugars.len(), part.n_states(),
            psort.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
            py_p.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
            pops.flags.len()
        );
        let _ = np;
        checked += 1;
    }
    if checked == 0 {
        return skip_unless_required("no pop_fixtures (scripts/tree/export_rust_pop.py)");
    }
    assert!(
        worst_c < 1e-6,
        "partition centres differ from Python's by {worst_c}"
    );
    assert!(worst_cnt < 1e-9, "counting differs from Python's");
    assert!(
        worst_rb0 < 5e-4,
        "RB over the last torsion differs from Python's by {worst_rb0}"
    );
}
