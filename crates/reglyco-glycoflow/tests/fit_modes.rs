//! The chosen glycan and the extension of `fit::fit_site` on a real site. Needs the licensed model
//! and a fixture directory (a manifest of the batch runner), so the tests are ignored by default:
//!
//!   GLYCOFLOW_MODEL=<model dir> REGLYCO_FIT_FIXTURES=<dir with manifest.jsonl> \
//!   [REGLYCO_FIT_DEVICE=cpu|cuda] cargo test --release -p reglyco-glycoflow --test fit_modes -- --ignored
//!
//! The site is `3ZNL_D154` (a single GlcNAc on Asn, X-ray 2.5 A, the map does not hold it).

use std::path::{Path, PathBuf};

use glycoflow_core::model::Precision;
use glysys::{BuildOptions, Structure, read_pdb};
use reglyco_density::DensityMap;
use reglyco_glycoflow::fit::{FitInput, FitOptions, Method, SiteResult, fit_site, parse_site};
use reglyco_glycoflow::{ComputeDevice, GlycoflowModel};
use serde_json::Value;

const DEPOSITED: &str = "DGlcpNAcb1-OH";
const CHITOBIOSE: &str = "DGlcpNAcb1-4DGlcpNAcb1-OH";

struct Site {
    model: GlycoflowModel,
    structure: Structure,
    text: Option<String>,
    map: DensityMap,
    host: Option<String>,
}

fn load() -> Site {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let device = match std::env::var("REGLYCO_FIT_DEVICE").as_deref() {
        Ok("cuda") => ComputeDevice::Cuda,
        _ => ComputeDevice::Cpu,
    };
    let model =
        GlycoflowModel::load(Path::new(&var("GLYCOFLOW_MODEL")), device, Precision::F32).unwrap();
    let dir = PathBuf::from(var("REGLYCO_FIT_FIXTURES"));
    for line in std::fs::read_to_string(dir.join("manifest.jsonl"))
        .unwrap()
        .lines()
    {
        let entry: Value = serde_json::from_str(line).unwrap();
        for site in entry["sites"].as_array().into_iter().flatten() {
            if site["name"] != "3ZNL_D154" {
                continue;
            }
            let build = BuildOptions {
                lone_residues: true,
                add_water: false,
                add_ions: false,
                ..BuildOptions::default()
            };
            let pdb = site["pdb"].as_str().unwrap();
            return Site {
                model,
                structure: read_pdb(pdb, &build).unwrap(),
                text: std::fs::read_to_string(pdb).ok(),
                map: DensityMap::open(site["map"].as_str().unwrap()).unwrap(),
                host: site["host_class"].as_str().map(String::from),
            };
        }
    }
    panic!("3ZNL_D154 is not in the manifest");
}

fn run(
    s: &Site,
    sequence: Option<&str>,
    extend_to: Option<&str>,
    members: usize,
) -> reglyco_glycoflow::Result<SiteResult> {
    let mut input = FitInput::new(
        &s.structure,
        s.text.as_deref(),
        &s.map,
        &s.model,
        parse_site("D:154").unwrap(),
        "3ZNL_D154",
        Method::Xray,
    );
    input.host_class = s.host.as_deref();
    input.sequence = sequence;
    input.extend_to = extend_to;
    fit_site(
        &input,
        &FitOptions {
            members,
            ..FitOptions::default()
        },
    )
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL and REGLYCO_FIT_FIXTURES"]
fn a_chosen_glycan_starts_from_the_matching_deposit() {
    let s = load();
    let r = run(&s, Some(CHITOBIOSE), None, 0).unwrap();
    let origin = |p: &str| {
        r.verdicts
            .residues
            .iter()
            .find(|x| x.path == p)
            .map(|x| x.origin.clone())
    };
    assert_eq!(r.verdicts.residues.len(), 2);
    assert_eq!(origin("r").as_deref(), Some("deposited"));
    assert_eq!(origin("r/4").as_deref(), Some("chosen"));
    assert_eq!(r.summary["chosen"]["matched"], serde_json::json!(["r"]));
    assert!(r.verdicts.added.is_empty());
    assert!(
        r.model_pdb
            .lines()
            .filter(|l| l.starts_with("HETATM"))
            .count()
            > 20
    );
    // the deposited glycan itself as the choice is the deposit's tree
    let same = run(&s, Some(DEPOSITED), None, 0).unwrap();
    assert_eq!(same.verdicts.residues.len(), 1);
    assert_eq!(same.verdicts.residues[0].origin, "deposited");
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL and REGLYCO_FIT_FIXTURES"]
fn an_extension_grows_by_the_rules_and_keeps_the_rest_as_an_ensemble() {
    let s = load();
    let r = run(&s, None, Some(CHITOBIOSE), 4).unwrap();
    let e = &r.summary["extend_to"];
    assert_eq!(e["target"], CHITOBIOSE);
    let held = r.verdicts.residues.len();
    let beyond = e["beyond"].as_array().unwrap().len();
    // the model and what lies beyond it are the target
    println!(
        "held {held}, beyond {beyond}, ensemble {}",
        r.extend.is_some()
    );
    assert_eq!(held + beyond, 2);
    assert_eq!(e["reached"], beyond == 0);
    if beyond > 0 {
        // the map did not support the second residue: the ensemble of the rest comes with the result
        assert!(r.extend.is_some());
        assert_eq!(r.extend.as_ref().unwrap().fit.problem.sequence, CHITOBIOSE);
    } else {
        assert_eq!(r.verdicts.added, vec!["r/4".to_string()]);
    }
    // a target that does not hold the glycan fitted is refused
    assert!(run(&s, None, Some("DManpa1-OH"), 0).is_err());
}
