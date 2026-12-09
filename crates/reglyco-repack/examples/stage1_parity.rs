//! Stage 1 of this crate against the frozen pipeline over a whole benchmark
//! set: `cargo run --release -p reglyco-repack --example stage1_parity -- sites_crystal.json`
//! (the file is written by GlycoRepack's `export/export_stage1.py --full`).
use reglyco_repack::features::{NAMES, site_terms};
use reglyco_repack::geometry::V3;
use reglyco_repack::grid;
use reglyco_repack::packer::{PackerAnchor, PackerProbe};
use reglyco_repack::pocket::{Pocket, PocketResidue, side_chain_atoms};
use reglyco_repack::prior::Prior;
use reglyco_repack::score::Scorer;

#[derive(serde::Deserialize)]
struct Sites {
    set: String,
    sites: Vec<Site>,
}

#[derive(serde::Deserialize)]
struct Site {
    aa: Vec<String>,
    offset: Vec<i32>,
    bb: Vec<Vec<Option<f64>>>,
    sc: Vec<Vec<Option<f64>>>,
    input_chi: [Option<f64>; 2],
    probe_chi1: Vec<[Option<f64>; 3]>,
    probe_chi2: Vec<Vec<[Option<f64>; 3]>>,
    features: Vec<[f64; 16]>,
    score: Vec<f64>,
    selected: Vec<usize>,
    rmsd: Vec<f64>,
}

fn point(values: &[Option<f64>], slot: usize) -> Option<V3> {
    Some([
        values[slot * 3]?,
        values[slot * 3 + 1]?,
        values[slot * 3 + 2]?,
    ])
}

fn mixture(rows: &[[Option<f64>; 3]]) -> Option<Vec<[f64; 3]>> {
    rows.iter()
        .map(|row| Some([row[0]?, row[1]?, row[2]?]))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: stage1_parity <sites.json>")?;
    let sites: Sites = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let scorer = Scorer::frozen();
    let mut worst = [0.0f64; 16];
    let (mut worst_score, mut same_top, mut same_list) = (0.0f64, 0usize, 0usize);
    let (mut rmsd_pipeline, mut rmsd_crate) = (0.0, 0.0);
    let started = std::time::Instant::now();
    for site in &sites.sites {
        let pocket = Pocket {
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
        };
        let probe = (|| {
            Some(PackerProbe {
                chi1: mixture(&site.probe_chi1)?,
                chi2: [
                    mixture(&site.probe_chi2[0])?,
                    mixture(&site.probe_chi2[1])?,
                    mixture(&site.probe_chi2[2])?,
                ],
            })
        })();
        let packer = PackerAnchor {
            input_chi: site.input_chi,
            probe,
        };
        let candidates = grid::candidates(site.input_chi[0]);
        let poses = grid::poses(
            pocket.anchor().ok_or("an anchor without N, CA, CB")?,
            &candidates,
        );
        let terms = site_terms(&pocket, &poses, &packer, Prior::frozen());
        for (mine, theirs) in terms.iter().zip(&site.features) {
            for j in 0..16 {
                worst[j] = worst[j].max((mine.0[j] - theirs[j]).abs() / (1.0 + theirs[j].abs()));
            }
        }
        let scores = terms
            .iter()
            .map(|(terms, _)| scorer.score(terms))
            .collect::<Vec<_>>();
        for (mine, theirs) in scores.iter().zip(&site.score) {
            worst_score = worst_score.max((mine - theirs).abs());
        }
        let list = scorer.diverse(&scores, &candidates, 12);
        same_list += usize::from(list == site.selected);
        same_top += usize::from(list.first() == site.selected.first());
        rmsd_pipeline += site.rmsd[site.selected[0]];
        rmsd_crate += site.rmsd[list[0]];
    }
    let n = sites.sites.len();
    println!(
        "set {}: {n} sites, {:.2} s per site",
        sites.set,
        started.elapsed().as_secs_f64() / n as f64
    );
    println!("largest |difference| / (1 + |value|) per term:");
    for (name, value) in NAMES.iter().zip(worst) {
        println!("  {name:<16} {value:.2e}");
    }
    println!("largest |difference| of a score: {worst_score:.2e}");
    println!("same best candidate: {same_top} / {n}; same short list of 12: {same_list} / {n}");
    println!(
        "first-sugar RMSD of the best candidate, unweighted mean: pipeline {:.4} A, crate {:.4} A",
        rmsd_pipeline / n as f64,
        rmsd_crate / n as f64
    );
    Ok(())
}
