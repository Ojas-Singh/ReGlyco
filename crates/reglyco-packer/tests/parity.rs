//! The port against LigandMPNN itself, on a case written by GlycoRepack's
//! `export/export_packer.py`. The weights (14 MB) and the case are not in
//! the repository: set `REGLYCO_PACKER_DIR` to the export's folder to run
//! these; without it they pass without checking anything.

use reglyco_packer::model::{Input, P3};
use reglyco_packer::tensors::Tensors;
use reglyco_packer::{Packer, STEPS};

fn folder() -> Option<std::path::PathBuf> {
    let folder = std::path::PathBuf::from(std::env::var_os("REGLYCO_PACKER_DIR")?);
    folder
        .join("packer.safetensors")
        .is_file()
        .then_some(folder)
}

struct Case {
    tensors: Tensors,
    input: Input,
}

fn points<const N: usize>(values: &[f32]) -> Vec<[P3; N]> {
    values
        .chunks(N * 3)
        .map(|row| std::array::from_fn(|a| std::array::from_fn(|x| row[a * 3 + x])))
        .collect()
}

fn case(folder: &std::path::Path, name: &str) -> Case {
    let tensors = Tensors::parse(&std::fs::read(folder.join(name)).unwrap()).unwrap();
    let integers = |name: &str| tensors.integers(name).unwrap().1.to_vec();
    let input = Input {
        backbone: points::<4>(tensors.any_floats("in.X").unwrap().1),
        sequence: integers("in.S").into_iter().map(|v| v as usize).collect(),
        residue_index: integers("in.R_idx"),
        chain: integers("in.chain_labels"),
        // The ligand atoms the first residue sees (the cases have at most sixteen, so it sees them all).
        ligand: {
            // The mask is written as floats without a ligand and as integers with one.
            let mask = match tensors.any_floats("in.Y_m") {
                Ok((_, values)) => values.to_vec(),
                Err(_) => integers("in.Y_m").into_iter().map(|v| v as f32).collect(),
            };
            let y = tensors.any_floats("in.Y").unwrap().1;
            let types = integers("in.Y_t");
            (0..16)
                .filter(|m| mask[*m] > 0.0)
                .map(|m| ([y[m * 3], y[m * 3 + 1], y[m * 3 + 2]], types[m] as usize))
                .collect()
        },
    };
    Case { tensors, input }
}

fn worst(mine: &[f32], theirs: &[f32]) -> f32 {
    assert_eq!(mine.len(), theirs.len());
    mine.iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn the_encoder_and_decoder_match_ligandmpnn() {
    network("packer_case_0.safetensors", 0);
}

/// The same with a GlcNAc as ligand context, as a candidate is repacked.
#[test]
fn the_encoder_and_decoder_match_ligandmpnn_with_a_ligand() {
    network("packer_case_ligand.safetensors", 14);
}

fn network(name: &str, ligand_atoms: usize) {
    let Some(folder) = folder() else { return };
    let packer = Packer::load(&std::fs::read(folder.join("packer.safetensors")).unwrap()).unwrap();
    let case = case(&folder, name);
    assert_eq!(case.input.ligand.len(), ligand_atoms);
    // The network reads the backbone as the builder idealizes it (the atoms of the first decoder call), not as given.
    let first = points::<14>(case.tensors.any_floats("dec0.X").unwrap().1);
    let ideal = Input {
        backbone: first
            .iter()
            .map(|atoms| [atoms[0], atoms[1], atoms[2], atoms[3]])
            .collect(),
        ..case.input.clone()
    };
    let encoded = packer.model().encode(&ideal);
    let (_, neighbours) = case.tensors.integers("enc.E_idx").unwrap();
    assert_eq!(
        encoded.neighbours,
        neighbours.iter().map(|v| *v as usize).collect::<Vec<_>>()
    );
    let h_v = worst(&encoded.h_v, case.tensors.any_floats("enc.h_V").unwrap().1);
    let h_e = worst(&encoded.h_e, case.tensors.any_floats("enc.h_E").unwrap().1);
    println!("encoder: node states within {h_v:.2e}, edge states within {h_e:.2e}");
    assert!(h_v < 2e-3 && h_e < 2e-3);
    for step in 0..STEPS {
        let atoms = points::<14>(case.tensors.any_floats(&format!("dec{step}.X")).unwrap().1);
        let present = case
            .tensors
            .any_floats(&format!("dec{step}.X_m"))
            .unwrap()
            .1
            .chunks(14)
            .map(|row| std::array::from_fn(|a| row[a] > 0.0))
            .collect::<Vec<[bool; 14]>>();
        let mixtures = packer.model().decode(&ideal, &encoded, &atoms, &present);
        let float = |name: &str| {
            case.tensors
                .any_floats(&format!("dec{step}.{name}"))
                .unwrap()
                .1
        };
        let (mean, concentration, logits) = (
            worst(&mixtures.mean, float("mean")),
            worst(&mixtures.concentration, float("concentration")),
            worst(&mixtures.logits, float("logits")),
        );
        println!(
            "decoder call {step}: mean within {mean:.2e}, concentration within {concentration:.2e} (largest {:.0}), logits within {logits:.2e}",
            float("concentration").iter().copied().fold(0.0, f32::max)
        );
        assert!(mean < 5e-3 && logits < 5e-3, "decoder call {step}");
    }
}

#[test]
fn atoms_are_built_from_torsions_as_ligandmpnn_builds_them() {
    let Some(folder) = folder() else { return };
    let packer = Packer::load(&std::fs::read(folder.join("packer.safetensors")).unwrap()).unwrap();
    let case = case(&folder, "packer_case_0.safetensors");
    let chi = case.tensors.any_floats("out.sample").unwrap().1;
    let theirs = points::<14>(case.tensors.any_floats("out.X").unwrap().1);
    let (mut worst_side, mut worst_oxygen) = (0.0f32, 0.0f32);
    for (i, expected) in theirs.iter().enumerate() {
        let residue_type = case.input.sequence[i];
        let atoms = packer.builder().atoms(
            residue_type,
            &case.input.backbone[i],
            std::array::from_fn(|k| chi[i * 4 + k]),
        );
        let exists = packer.builder().exists(residue_type);
        for slot in (0..14).filter(|slot| exists[*slot]) {
            let d = (0..3)
                .map(|x| (atoms[slot][x] - expected[slot][x]).powi(2))
                .sum::<f32>()
                .sqrt();
            if slot == 3 {
                worst_oxygen = worst_oxygen.max(d);
            } else {
                worst_side = worst_side.max(d);
            }
        }
    }
    println!(
        "built atoms: within {worst_side:.2e} A; the carbonyl oxygen within {worst_oxygen:.2e} A"
    );
    assert!(worst_side < 2e-3 && worst_oxygen < 2e-2);
}
