//! A Build with Repack and the packer's weights: the first sugar is placed
//! from the protein around the site, the glycan is built on that pose and
//! repaired. The weights (14 MB) are not in the repository: set
//! `REGLYCO_PACKER_DIR` to the folder that holds `packer.safetensors` to run
//! this; without it the test passes without checking anything.

use reglyco_workflow::{AssetData, InputAssets, PACKER_ASSET, ReGlycoRunRequestV1, execute};
use serde_json::json;

fn request(repack: bool) -> ReGlycoRunRequestV1 {
    serde_json::from_value(json!({
        "schemaVersion": reglyco_workflow::SCHEMA_VERSION,
        "workflow": "site_build",
        "profile": "public",
        "input": { "kind": "upload", "label": "mini.pdb", "asset": "protein.pdb", "sha256": "test" },
        "assignments": [{
            "id": "a1",
            "site": { "model": 1, "chain": "A", "residueNumber": 1, "insertionCode": null },
            "residueName": "ASN",
            "glycanId": "scan",
            "anomer": "beta",
            "provenance": "manual",
            "glycanAsset": "glycan.pdb",
        }],
        "options": { "postRelax": false, "scanRotamers": false, "repack": repack },
        "createdAt": "2026-01-01T00:00:00Z",
    }))
    .expect("request")
}

fn assets(packer: Option<Vec<u8>>) -> InputAssets {
    let folder = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("test-data");
    let model = std::fs::read_to_string(folder.join("asn-glcnac.pdb")).unwrap();
    let protein = model
        .lines()
        .filter(|line| line.starts_with("ATOM"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut assets = InputAssets::new();
    assets.insert("protein.pdb".into(), AssetData::Text(protein + "\nEND\n"));
    assets.insert(
        "glycan.pdb".into(),
        AssetData::Text(std::fs::read_to_string(folder.join("scan-glycan.pdb")).unwrap()),
    );
    if let Some(packer) = packer {
        assets.insert(PACKER_ASSET.into(), AssetData::Bytes(packer));
    }
    assets
}

#[test]
fn a_build_with_repack_places_the_first_sugar() {
    let Some(folder) = std::env::var_os("REGLYCO_PACKER_DIR") else {
        return;
    };
    let weights = std::fs::read(std::path::Path::new(&folder).join("packer.safetensors")).unwrap();
    let bundle = execute(&request(true), &assets(Some(weights))).expect("the build runs");
    let analysis = &bundle.report.analysis;
    let site = &analysis["place"]["sites"][0];
    assert_eq!(site["status"], "placed", "{}", analysis["place"]);
    assert_eq!(
        analysis["repack"]["sites"][0]["status"], "repaired",
        "{}",
        analysis["repack"]
    );
    assert_eq!(
        analysis["searchDiagnostics"]["sites"][0]["severeClash"],
        false
    );

    // The glycan stands on the placed pose: its C1 and the asparagine's ND2 are where Place put them.
    let pdb = bundle
        .artifacts
        .iter()
        .find(|artifact| artifact.name == "result.pdb")
        .and_then(|artifact| match &artifact.data {
            AssetData::Text(text) => Some(text.clone()),
            AssetData::Bytes(_) => None,
        })
        .expect("the built model");
    let placed = |key: &str, index: usize| -> [f64; 3] {
        serde_json::from_value(site["placement"][key][index].clone()).unwrap()
    };
    let apart =
        |a: [f64; 3], b: [f64; 3]| (0..3).map(|x| (a[x] - b[x]).powi(2)).sum::<f64>().sqrt();
    let nd2 = pdb
        .lines()
        .find(|line| line.starts_with("ATOM") && line[12..16].trim() == "ND2")
        .map(|line| {
            [30..38, 38..46, 46..54].map(|range| line[range].trim().parse::<f64>().unwrap())
        })
        .unwrap();
    // Repair holds every heavy atom near where it starts.
    assert!(
        apart(nd2, placed("side", 1)) < 0.3,
        "ND2 moved {}",
        apart(nd2, placed("side", 1))
    );
    let c1 = pdb
        .lines()
        .filter(|line| line.starts_with("HETATM") || line.starts_with("ATOM"))
        .filter(|line| line[12..16].trim() == "C1")
        .map(|line| {
            [30..38, 38..46, 46..54].map(|range| line[range].trim().parse::<f64>().unwrap())
        })
        .min_by(|a, b| apart(*a, nd2).total_cmp(&apart(*b, nd2)))
        .unwrap();
    assert!(
        apart(c1, placed("root", 0)) < 0.3,
        "C1 is {} from the placed one",
        apart(c1, placed("root", 0))
    );
}

#[test]
fn without_the_weights_the_build_goes_on_as_before() {
    let bundle = execute(&request(true), &assets(None)).expect("the build runs");
    assert!(bundle.report.analysis.get("place").is_none());
    assert_eq!(
        bundle.report.analysis["repack"]["sites"][0]["status"],
        "repaired"
    );
}
