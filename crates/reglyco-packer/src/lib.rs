//! LigandMPNN's side-chain packer (Dauparas et al.; weights
//! `ligandmpnn_sc_v_32_002_16`, MIT licence) in plain Rust: given a
//! backbone, its sequence and optionally the atoms of a ligand, it places
//! every side chain.
//!
//! The network reads the backbone once ([`model::Model::encode`]) and is
//! then asked three times for the χ angles of every residue given the side
//! chains as they currently are ([`model::Model::decode`]); each answer is a
//! mixture of von Mises components per χ, and its most likely angle becomes
//! the next guess. Atoms are built from χ angles with ideal geometry
//! ([`fk::Builder`]).
//!
//! Where the reference implementation starts from random χ angles and draws
//! sixteen samples per step, keeping the likeliest, this port starts from
//! χ = 0 and takes the likeliest component mean, so that the same input
//! always packs the same way.
//!
//! The weights are not part of the crate: [`Packer::load`] takes the bytes of
//! `packer.safetensors` (written by GlycoRepack's `export/export_packer.py`).

pub mod fk;
pub mod model;
pub mod tensors;

use fk::Builder;
use model::{Encoded, Input, Mixtures, Model, P3};
pub use tensors::WeightsError;

/// The packer's residue alphabet, by one-letter code.
pub const ALPHABET: &str = "ACDEFGHIKLMNPQRSTVWYX";
/// The steps of a packing: each one asks the decoder again.
pub const STEPS: usize = 3;

/// Index of a residue in [`ALPHABET`] from its three-letter name (`X` for anything else).
pub fn residue_type(name: &str) -> usize {
    let letter = match name {
        "ALA" => 'A',
        "CYS" | "CYX" | "CYM" => 'C',
        "ASP" | "ASH" => 'D',
        "GLU" | "GLH" => 'E',
        "PHE" => 'F',
        "GLY" => 'G',
        "HIS" | "HID" | "HIE" | "HIP" => 'H',
        "ILE" => 'I',
        "LYS" | "LYN" => 'K',
        "LEU" => 'L',
        "MET" | "MSE" => 'M',
        "ASN" | "NLN" => 'N',
        "PRO" | "HYP" => 'P',
        "GLN" => 'Q',
        "ARG" => 'R',
        "SER" => 'S',
        "THR" => 'T',
        "VAL" => 'V',
        "TRP" => 'W',
        "TYR" => 'Y',
        _ => 'X',
    };
    ALPHABET.find(letter).expect("a letter of the alphabet")
}

pub struct Packer {
    model: Model,
    builder: Builder,
}

/// A packed structure.
pub struct Packed {
    /// χ1 to χ4 of every residue (radians; unused ones are 0).
    pub chi: Vec<[f32; 4]>,
    /// Atoms in atom14 order: N, CA, C, O, CB and the side chain as AlphaFold orders it.
    pub atoms: Vec<[P3; 14]>,
    /// Which atom14 slots each residue has.
    pub present: Vec<[bool; 14]>,
    encoded: Encoded,
}

/// The packer's densities for one residue's first two χ angles.
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    /// χ1 with the residue's side chain hidden: (mean, concentration, logit) per component.
    pub chi1: Vec<[f64; 3]>,
    /// χ2 with χ1 set to each of `wells` and the atoms beyond the γ atom hidden.
    pub chi2: Vec<Vec<[f64; 3]>>,
}

/// exp(−|x|) I₀(x) (Abramowitz and Stegun 9.8.1, 9.8.2).
fn i0e(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.75 {
        let t = (x / 3.75).powi(2);
        (1.0 + t
            * (3.5156229
                + t * (3.0899424
                    + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813))))))
            * (-ax).exp()
    } else {
        let t = 3.75 / ax;
        (0.39894228
            + t * (0.01328592
                + t * (0.00225319
                    + t * (-0.00157565
                        + t * (0.00916281
                            + t * (-0.02057706
                                + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))))))))
            / ax.sqrt()
    }
}

/// The likeliest of a mixture's component means.
fn mode(components: &[[f32; 3]; 3]) -> f32 {
    let density = |x: f64| {
        components
            .iter()
            .map(|[mean, concentration, logit]| {
                let (mean, concentration) = (*mean as f64, *concentration as f64);
                (*logit as f64 + concentration * ((x - mean).cos() - 1.0)).exp()
                    / i0e(concentration)
            })
            .sum::<f64>()
    };
    let best = components
        .iter()
        .map(|component| component[0] as f64)
        .max_by(|a, b| density(*a).total_cmp(&density(*b)))
        .expect("three components");
    best.sin().atan2(best.cos()) as f32
}

impl Packer {
    /// From the bytes of `packer.safetensors`.
    pub fn load(weights: &[u8]) -> Result<Self, WeightsError> {
        let tensors = tensors::Tensors::parse(weights)?;
        Ok(Self {
            model: Model::load(&tensors)?,
            builder: Builder::load(&tensors)?,
        })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn builder(&self) -> &Builder {
        &self.builder
    }

    fn build(&self, input: &Input, chi: &[[f32; 4]]) -> Vec<[P3; 14]> {
        (0..chi.len())
            .map(|i| {
                self.builder
                    .atoms(input.sequence[i], &input.backbone[i], chi[i])
            })
            .collect()
    }

    /// Pack every side chain.
    pub fn pack(&self, input: &Input) -> Packed {
        let residues = input.backbone.len();
        let present = input
            .sequence
            .iter()
            .map(|t| self.builder.exists(*t))
            .collect::<Vec<_>>();
        let mut chi = vec![[0.0f32; 4]; residues];
        let mut atoms = self.build(input, &chi);
        // As in the reference, the network reads the backbone the builder
        // makes (ideal N, CA, C and O in each residue's frame), not the input's.
        let ideal = Input {
            backbone: atoms
                .iter()
                .map(|atoms| [atoms[0], atoms[1], atoms[2], atoms[3]])
                .collect(),
            ..input.clone()
        };
        let encoded = self.model.encode(&ideal);
        for _ in 0..STEPS {
            let mixtures = self.model.decode(input, &encoded, &atoms, &present);
            for (i, angles) in chi.iter_mut().enumerate() {
                for (k, angle) in angles
                    .iter_mut()
                    .enumerate()
                    .take(self.builder.chi_count(input.sequence[i]))
                {
                    *angle = mode(&mixtures.of(i, k));
                }
            }
            atoms = self.build(input, &chi);
        }
        Packed {
            chi,
            atoms,
            present,
            encoded,
        }
    }

    /// Ask the decoder about one residue of a packed structure: the density
    /// of its χ1 with its side chain hidden, and of its χ2 with χ1 set to
    /// each of `wells` (radians) and everything beyond the γ atom hidden.
    pub fn probe(&self, input: &Input, packed: &Packed, residue: usize, wells: &[f64]) -> Probe {
        let components = |mixtures: &Mixtures, chi: usize| {
            mixtures
                .of(residue, chi)
                .iter()
                .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
                .collect::<Vec<_>>()
        };
        let mut present = packed.present.clone();
        for slot in present[residue].iter_mut().skip(5) {
            *slot = false;
        }
        let chi1 = components(
            &self
                .model
                .decode(input, &packed.encoded, &packed.atoms, &present),
            0,
        );
        present[residue] = packed.present[residue];
        for slot in present[residue].iter_mut().skip(6) {
            *slot = false;
        }
        let chi2 = wells
            .iter()
            .map(|well| {
                let mut chi = packed.chi[residue];
                chi[0] = *well as f32;
                let mut atoms = packed.atoms.clone();
                atoms[residue] =
                    self.builder
                        .atoms(input.sequence[residue], &input.backbone[residue], chi);
                components(
                    &self.model.decode(input, &packed.encoded, &atoms, &present),
                    1,
                )
            })
            .collect();
        Probe { chi1, chi2 }
    }
}

/// Names of the atom14 slots of a residue type (AlphaFold's order): N, CA, C,
/// O, CB, then the side chain. Slots the type lacks are empty.
pub fn atom14_names(residue_type: usize) -> [&'static str; 14] {
    const NAMES: [&[&str]; 21] = [
        &["N", "CA", "C", "O", "CB"],                           // A
        &["N", "CA", "C", "O", "CB", "SG"],                     // C
        &["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],       // D
        &["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"], // E
        &[
            "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ",
        ], // F
        &["N", "CA", "C", "O"],                                 // G
        &["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"], // H
        &["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],      // I
        &["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],   // K
        &["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],       // L
        &["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],         // M
        &["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],       // N
        &["N", "CA", "C", "O", "CB", "CG", "CD"],               // P
        &["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"], // Q
        &[
            "N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2",
        ], // R
        &["N", "CA", "C", "O", "CB", "OG"],                     // S
        &["N", "CA", "C", "O", "CB", "OG1", "CG2"],             // T
        &["N", "CA", "C", "O", "CB", "CG1", "CG2"],             // V
        &[
            "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE2", "CE3", "NE1", "CZ2", "CZ3", "CH2",
        ], // W
        &[
            "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH",
        ], // Y
        &["N", "CA", "C", "O"],                                 // X
    ];
    let names = NAMES[residue_type];
    std::array::from_fn(|slot| names.get(slot).copied().unwrap_or(""))
}
