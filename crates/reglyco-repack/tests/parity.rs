//! The crate against the frozen GlycoRepack pipeline, on sites of its open
//! benchmark sets (post-2021 deposited backbones and AlphaFold 3 backbones).
//! `tests/fixtures/*.json` are written by GlycoRepack's
//! `export/export_stage1.py`: the pocket and the packer's probe as the
//! pipeline had them, and what it computed.

use reglyco_repack::features::{NAMES, site_terms};
use reglyco_repack::geometry::V3;
use reglyco_repack::glyco::Free;
use reglyco_repack::grid;
use reglyco_repack::packer::{PackerAnchor, PackerProbe};
use reglyco_repack::pocket::{Pocket, PocketResidue, side_chain_atoms};
use reglyco_repack::prior::Prior;
use reglyco_repack::score::Scorer;

#[derive(serde::Deserialize)]
struct Fixtures {
    sites: Vec<Site>,
}

#[derive(serde::Deserialize)]
struct Site {
    name: String,
    aa: Vec<String>,
    offset: Vec<i32>,
    /// Per residue: N, CA, C, O, CB flattened (null where absent).
    bb: Vec<Vec<Option<f64>>>,
    /// Per residue: nine side-chain slots flattened, in the topology's order.
    sc: Vec<Vec<Option<f64>>>,
    input_chi: [Option<f64>; 2],
    probe_chi1: Vec<[f64; 3]>,
    probe_chi2: Vec<Vec<[f64; 3]>>,
    free: Vec<Free>,
    features: Vec<[f64; 16]>,
    feature_rows: Vec<usize>,
    score: Vec<f64>,
    selected: Vec<usize>,
    side_first: Vec<V3>,
    root_first: Vec<V3>,
    side_last: Vec<V3>,
    root_last: Vec<V3>,
}

fn point(values: &[Option<f64>], slot: usize) -> Option<V3> {
    Some([
        values[slot * 3]?,
        values[slot * 3 + 1]?,
        values[slot * 3 + 2]?,
    ])
}

fn pocket(site: &Site) -> Pocket {
    Pocket {
        residues: (0..site.aa.len())
            .map(|r| PocketResidue {
                amino_acid: site.aa[r].clone(),
                offset: site.offset[r],
                backbone: [0, 1, 2, 3, 4].map(|slot| point(&site.bb[r], slot)),
                side_chain: side_chain_atoms(&site.aa[r])
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, name)| {
                        point(&site.sc[r], slot).map(|at| (name.clone(), at))
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn check(fixtures: &str) {
    let fixtures: Fixtures = serde_json::from_str(fixtures).unwrap();
    assert!(!fixtures.sites.is_empty());
    for site in &fixtures.sites {
        let pocket = pocket(site);
        let packer = PackerAnchor {
            input_chi: site.input_chi,
            probe: Some(PackerProbe {
                chi1: site.probe_chi1.clone(),
                chi2: [0, 1, 2].map(|well| site.probe_chi2[well].clone()),
            }),
        };
        let candidates = grid::candidates(site.input_chi[0]);
        assert_eq!(candidates.len(), 720);
        for (row, expected) in site.feature_rows.iter().zip(&site.free) {
            for j in 0..6 {
                assert!(
                    (candidates[*row][j] - expected[j]).abs() < 1e-6,
                    "{} candidate {row} torsion {j}",
                    site.name
                );
            }
        }
        let poses = grid::poses(pocket.anchor().unwrap(), &candidates);
        // The built atoms, in the pocket's frame, to the fixture's float32 precision.
        for (pose, side, root) in [
            (&poses[0], &site.side_first, &site.root_first),
            (&poses[719], &site.side_last, &site.root_last),
        ] {
            for (mine, theirs) in pose
                .side
                .iter()
                .chain(pose.root.iter())
                .zip(side.iter().chain(root.iter()))
            {
                for axis in 0..3 {
                    assert!(
                        (mine[axis] - theirs[axis]).abs() < 2e-5,
                        "{}: {mine:?} vs {theirs:?}",
                        site.name
                    );
                }
            }
        }
        let terms = site_terms(&pocket, &poses, &packer, Prior::frozen());
        let scorer = Scorer::frozen();
        for (row, expected) in site.feature_rows.iter().zip(&site.features) {
            for j in 0..16 {
                let (mine, theirs) = (terms[*row].0[j], expected[j]);
                // The pipeline keeps float32 features; products of two terms carry both errors.
                let tolerance = 2e-4 * (1.0 + theirs.abs());
                assert!(
                    (mine - theirs).abs() < tolerance,
                    "{} candidate {row} {}: {mine} vs {theirs}",
                    site.name,
                    NAMES[j]
                );
            }
        }
        let scores = terms
            .iter()
            .map(|(terms, _)| scorer.score(terms))
            .collect::<Vec<_>>();
        for (mine, theirs) in scores.iter().zip(&site.score) {
            assert!(
                (mine - theirs).abs() < 2e-3,
                "{}: score {mine} vs {theirs}",
                site.name
            );
        }
        assert_eq!(
            scorer.diverse(&scores, &candidates, 12),
            site.selected,
            "{}: the short list",
            site.name
        );
    }
}

#[test]
fn stage1_matches_the_pipeline_on_deposited_backbones() {
    check(include_str!("fixtures/fixtures_crystal.json"));
}

#[test]
fn stage1_matches_the_pipeline_on_alphafold_backbones() {
    check(include_str!("fixtures/fixtures_apo.json"));
}

#[derive(serde::Deserialize)]
struct RerankFixtures {
    sites: Vec<RerankSite>,
}

#[derive(serde::Deserialize)]
struct RerankSite {
    name: String,
    energy: Vec<Option<f64>>,
    /// packer_chi1, packer_2nd, packer_2nd_flip, bb_prior of each candidate.
    terms: Vec<[f64; 4]>,
    chosen: usize,
}

/// The final choice among five relaxed candidates, for every site of the
/// pipeline's frozen run on the 157 deposited backbones.
#[test]
fn the_rerank_makes_the_pipelines_choice_at_every_site() {
    let fixtures: RerankFixtures =
        serde_json::from_str(include_str!("fixtures/rerank_crystal.json")).unwrap();
    assert_eq!(fixtures.sites.len(), 157);
    let rerank = reglyco_repack::score::Rerank::frozen();
    for site in &fixtures.sites {
        let terms = site
            .terms
            .iter()
            .map(|four| {
                let mut terms = [0.0; 16];
                terms[..4].copy_from_slice(four);
                terms
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rerank.choose(&site.energy, &terms),
            Some(site.chosen),
            "{}",
            site.name
        );
    }
}
