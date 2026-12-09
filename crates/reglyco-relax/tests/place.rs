//! Place on a small protein with one asparagine. The packer's weights
//! (14 MB) are not in the repository: set `REGLYCO_PACKER_DIR` to the folder
//! that holds `packer.safetensors` to run this; without it the test passes
//! without checking anything.

use glysys::{BuildOptions, ResidueId, read_pdb_str};
use reglyco_packer::Packer;
use reglyco_relax::place::{PlaceOptions, apply, place};

const MODEL: &str = include_str!("../../reglyco-workflow/test-data/asn-glcnac.pdb");

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|x| (a[x] - b[x]).powi(2)).sum::<f64>().sqrt()
}

#[test]
fn places_a_first_sugar_with_sound_chemistry() {
    let Some(folder) = std::env::var_os("REGLYCO_PACKER_DIR") else {
        return;
    };
    let weights = std::fs::read(std::path::Path::new(&folder).join("packer.safetensors")).unwrap();
    let packer = Packer::load(&weights).unwrap();
    // The model without its sugar.
    let protein = MODEL
        .lines()
        .filter(|line| line.starts_with("ATOM"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut structure = read_pdb_str(&protein, &BuildOptions::default()).unwrap();
    let anchor = structure
        .residues()
        .into_iter()
        .find(|residue| residue.name == "ASN")
        .map(|residue| residue.id)
        .unwrap();
    let placement = place(&structure, &anchor, &packer, &PlaceOptions::default()).unwrap();

    assert!(placement.candidates.len() <= 5 && !placement.candidates.is_empty());
    assert!(placement.candidates[placement.chosen].energy.is_some());
    // ND2-C1 is a bond, the amide is planar, the ring is a chair, nothing is inside the protein.
    let bond = distance(placement.side[1], placement.root[0]);
    assert!((1.38..1.52).contains(&bond), "ND2-C1 {bond}");
    assert!(
        placement.amide_deviation < 15.0,
        "amide {}",
        placement.amide_deviation
    );
    assert!(placement.ring_theta < 30.0, "ring {}", placement.ring_theta);
    assert!(placement.overlap < 0.6, "overlap {}", placement.overlap);
    // The same call gives the same answer.
    let again = place(&structure, &anchor, &packer, &PlaceOptions::default()).unwrap();
    assert_eq!(placement, again);

    apply(&mut structure, &placement).unwrap();
    let moved = structure
        .find_atom(&anchor, "ND2")
        .and_then(|atom| structure.atom(atom))
        .unwrap()
        .position;
    assert!(distance([moved.x, moved.y, moved.z], placement.side[1]) < 1.0e-9);
    let _: ResidueId = placement.anchor;
}
