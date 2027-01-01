//! `glycoflow.json` of a GlycoFlow-Tree model: network configuration, vocabulary and the constants the Python reference keeps
//! in module scope. Everything the network and the samplers need is read from here, so a checkpoint of the same
//! architecture needs no code change.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::model::ModelKind;
use crate::topology::{Vocab, ELEMENTS};

/// `glycoflow.tree.TreeConfig` (the mixture head only; `flow_*` fields of a flow-head checkpoint are ignored).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TreeConfig {
    pub n_elements: usize,
    pub n_atom_names: usize,
    pub n_residues: usize,
    pub n_link_codes: usize,
    pub dim: usize,
    pub pair_dim: usize,
    pub heads: usize,
    pub ff_mult: usize,
    pub enc_depth: usize,
    pub dec_depth: usize,
    pub slot_dim: usize,
    pub slot_depth: usize,
    pub mixtures: usize,
    #[serde(default = "mixture")]
    pub head: String,
    /// v13: a message-passing network over the glycan's bond graph (element, atom name, ring flag and the tetrahedral sense of
    /// every sp3 carbon) adds the chemistry of each sugar, each glycosidic link and each slot's atoms to the topology encoder
    #[serde(default)]
    pub atom_graph: bool,
    #[serde(default = "graph_dim")]
    pub graph_dim: usize,
    #[serde(default = "graph_layers")]
    pub graph_layers: usize,
    /// `false`: the residue-type and link-code tokens are not used (the model knows a sugar through its atoms only)
    #[serde(default = "yes")]
    pub use_res_tokens: bool,
    /// training only (residue and link tokens hidden per sugar); no effect on sampling
    #[serde(default)]
    pub token_drop: f32,
}

fn mixture() -> String {
    "mixture".to_string()
}
fn graph_dim() -> usize {
    128
}
fn graph_layers() -> usize {
    6
}
fn yes() -> bool {
    true
}

fn rbf_dist() -> Rbf {
    Rbf {
        bins: 24,
        max: 40.0,
    }
}
fn rbf_dmin() -> Rbf {
    Rbf {
        bins: 16,
        max: 24.0,
    }
}

/// Gaussian radial basis of a distance (`model.rbf`): `bins` centres on `[0, max]`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Rbf {
    pub bins: usize,
    pub max: f32,
}

/// Constants of `glycoflow/tree.py` and `glycoflow/pucker.py`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TreeConstants {
    /// bridge angle C1-O-Cx: mean and scale (radians) of the standard units the model works in
    #[serde(default = "angle_mean")]
    pub angle_mean: f32,
    #[serde(default = "angle_scale")]
    pub angle_scale: f32,
    /// angstrom per standard unit of a Cremer-Pople component
    #[serde(default = "pucker_scale")]
    pub pucker_scale: f32,
    /// bins of the tree distance between two sugars (the last one is "farther / unrelated")
    #[serde(default = "sdist_bins")]
    pub sdist_bins: usize,
    #[serde(default = "geo_dim")]
    pub geo_dim: usize,
    #[serde(default = "n_slot_types")]
    pub n_slot_types: usize,
    #[serde(default = "rbf_dist")]
    pub rbf_dist: Rbf,
    #[serde(default = "rbf_dmin")]
    pub rbf_dmin: Rbf,
    #[serde(default = "kappa_clamp")]
    pub kappa_clamp: [f32; 2],
    #[serde(default = "log_scale_clamp")]
    pub log_scale_clamp: [f32; 2],
    /// attention heads of the slot blocks
    #[serde(default = "head_dim_slots")]
    pub head_dim_slots: usize,
    /// volume (A^3) of three bond vectors below which a carbon has no tetrahedral sense (`model.CHIRAL_MIN_VOLUME`)
    #[serde(default = "chiral_min_volume")]
    pub chiral_min_volume: f64,
}

fn chiral_min_volume() -> f64 {
    1.2
}

fn angle_mean() -> f32 {
    2.03
}
fn angle_scale() -> f32 {
    0.07
}
fn pucker_scale() -> f32 {
    0.35
}
fn sdist_bins() -> usize {
    16
}
fn geo_dim() -> usize {
    52
}
fn n_slot_types() -> usize {
    7
}
fn kappa_clamp() -> [f32; 2] {
    [-3.0, 7.5]
}
fn log_scale_clamp() -> [f32; 2] {
    [-6.0, 3.0]
}
fn head_dim_slots() -> usize {
    4
}

impl Default for TreeConstants {
    fn default() -> Self {
        Self {
            angle_mean: angle_mean(),
            angle_scale: angle_scale(),
            pucker_scale: pucker_scale(),
            sdist_bins: sdist_bins(),
            geo_dim: geo_dim(),
            n_slot_types: n_slot_types(),
            rbf_dist: rbf_dist(),
            rbf_dmin: rbf_dmin(),
            kappa_clamp: kappa_clamp(),
            log_scale_clamp: log_scale_clamp(),
            head_dim_slots: head_dim_slots(),
            chiral_min_volume: chiral_min_volume(),
        }
    }
}

/// The relaxation of a rebuilt conformer (`scripts/tree_polish.py --vdw-margin 0.45 --w-rep 100 --steps 300`): Adam on
/// elastic restraints of the heavy-atom distances up to `local_bonds` bonds (and inside a residue), and a repulsion of
/// every heavy pair `repel_bonds` or more bonds apart (same residue or not) closer than the sum of the two van der Waals
/// radii minus `vdw_margin`. The radii are those of [`crate::quality::vdw_radius`] and the margin defaults to
/// [`crate::quality::TARGET`], the validity check's, so the relaxation aims at what the check accepts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolishSettings {
    #[serde(default = "p_steps")]
    pub steps: usize,
    #[serde(default = "p_lr")]
    pub lr: f32,
    #[serde(default = "p_w_rep")]
    pub w_rep: f32,
    /// angstrom subtracted from the radii sum to give the floor of a pair
    #[serde(default = "p_margin")]
    pub vdw_margin: f32,
    /// the radii the exporter used (element -> angstrom); empty or equal to the crate's `vdw_radius`, else loading fails
    #[serde(default)]
    pub radii: std::collections::BTreeMap<String, f32>,
    /// restraint weight of a pair up to `near_bonds` bonds apart / of the other restrained pairs
    #[serde(default = "p_w_near")]
    pub w_near: f32,
    #[serde(default = "p_w_far")]
    pub w_far: f32,
    #[serde(default = "p_near")]
    pub near_bonds: u8,
    #[serde(default = "p_local")]
    pub local_bonds: u8,
    #[serde(default = "p_repel")]
    pub repel_bonds: u8,
}

fn p_steps() -> usize {
    300
}
fn p_lr() -> f32 {
    0.02
}
fn p_w_rep() -> f32 {
    100.0
}
fn p_margin() -> f32 {
    crate::quality::TARGET as f32
}
fn p_w_near() -> f32 {
    100.0
}
fn p_w_far() -> f32 {
    30.0
}
fn p_near() -> u8 {
    2
}
fn p_local() -> u8 {
    3
}
fn p_repel() -> u8 {
    3
}

impl Default for PolishSettings {
    fn default() -> Self {
        Self {
            steps: p_steps(),
            lr: p_lr(),
            w_rep: p_w_rep(),
            vdw_margin: p_margin(),
            radii: Default::default(),
            w_near: p_w_near(),
            w_far: p_w_far(),
            near_bonds: p_near(),
            local_bonds: p_local(),
            repel_bonds: p_repel(),
        }
    }
}

/// The shape-preserving relaxation of v13 (`glycoflow.tree.relax.SHAPE_PRESERVING`, "R5"): the relaxation above plus an elastic
/// restraint on every ring-centroid distance below `cent_max` towards its value in the sampled conformer, contact floors per
/// pair class at the contact walls of the MD ensembles instead of the van der Waals floor, and a Gaussian well on the
/// donor-involving O / N pairs. The contact pairs are heavy atoms of different residues at least four bonds and at least
/// `min_sep` glycosidic linkages apart; a donor is a heavy O or N atom that carries a hydrogen in the built structure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShapeRelax {
    #[serde(default)]
    pub name: String,
    #[serde(default = "r_steps")]
    pub steps: usize,
    #[serde(default = "p_lr")]
    pub lr: f32,
    #[serde(default = "p_w_rep")]
    pub w_rep: f32,
    #[serde(default = "r_w_cent")]
    pub w_cent: f32,
    #[serde(default = "r_cent_max")]
    pub cent_max: f32,
    /// floors (angstrom) of the pair classes `CC` (C..C), `CP` (C..O or N), `DD` (donor-donor), `DA` (donor-acceptor) and `AA`
    /// (neither a donor); a pair of another class keeps its van der Waals floor
    #[serde(default)]
    pub contact_floors: std::collections::BTreeMap<String, f32>,
    /// depth of the well (kcal-like units of the objective), its centre and width (angstrom)
    #[serde(default)]
    pub well: f32,
    #[serde(default = "r_well_centre")]
    pub well_centre: f32,
    #[serde(default = "r_well_width")]
    pub well_width: f32,
    #[serde(default = "r_min_sep")]
    pub min_sep: usize,
}

fn r_steps() -> usize {
    600
}
fn r_w_cent() -> f32 {
    10.0
}
fn r_cent_max() -> f32 {
    12.0
}
fn r_well_centre() -> f32 {
    2.85
}
fn r_well_width() -> f32 {
    0.25
}
fn r_min_sep() -> usize {
    2
}

impl ShapeRelax {
    /// The floors by class, in the order CC, CP, DD, DA, AA (`None`: the class keeps its van der Waals floor).
    pub fn floors(&self) -> [Option<f32>; 5] {
        ["CC", "CP", "DD", "DA", "AA"].map(|k| self.contact_floors.get(k).copied())
    }
}

/// The residue library the model is paired with.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LibraryRef {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub sha256: String,
}

/// `glycoflow.json` of a tree model (`kind: "tree"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TreeMeta {
    pub kind: String,
    pub config: TreeConfig,
    pub vocab: Vocab,
    #[serde(default)]
    pub elements: Vec<String>,
    #[serde(default)]
    pub constants: TreeConstants,
    #[serde(default)]
    pub polish: PolishSettings,
    /// v13: the shape-preserving relaxation the engine uses by default when the model has it
    #[serde(default)]
    pub relax: Option<ShapeRelax>,
    #[serde(default)]
    pub library: LibraryRef,
    #[serde(default)]
    pub source: serde_json::Value,
}

impl TreeMeta {
    pub fn from_json_str(s: &str) -> Result<Self> {
        if ModelKind::of_json(s)? != ModelKind::Tree {
            return Err(Error::Invalid(
                "this is not a GlycoFlow-Tree model (glycoflow.json has no kind \"tree\"); load a GlycoFlow (flow) model with ModelMeta"
                    .into(),
            ));
        }
        let raw: serde_json::Value = serde_json::from_str(s)?;
        if raw["polish"].get("floor").is_some() && raw["polish"].get("vdw_margin").is_none() {
            return Err(Error::Invalid(
                "this model directory has the earlier relaxation (a uniform floor on pairs four or more bonds apart); \
                 export it again with the current scripts/export_tree_rust.py"
                    .into(),
            ));
        }
        let m: TreeMeta = serde_json::from_str(s)?;
        for (el, r) in &m.polish.radii {
            if (crate::quality::vdw_radius(el) as f32 - r).abs() > 1e-6 {
                return Err(Error::Invalid(format!(
                    "the model's van der Waals radius of {el} ({r}) is not the validity check's ({})",
                    crate::quality::vdw_radius(el)
                )));
            }
        }
        if let Some(r) = &m.relax {
            let finite = [
                r.lr,
                r.w_rep,
                r.w_cent,
                r.cent_max,
                r.well,
                r.well_centre,
                r.well_width,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0);
            if !finite
                || r.steps == 0
                || (r.well > 0.0 && r.well_width <= 0.0)
                || r.contact_floors
                    .values()
                    .any(|f| !f.is_finite() || *f <= 0.0)
            {
                return Err(Error::Invalid(
                    "the relax block of glycoflow.json has a negative, non-finite or zero setting (steps, a well without a width, a floor)".into(),
                ));
            }
            // the contact floors apply to pairs four or more bonds apart; the legacy repulsion list must hold all of them
            if m.polish.repel_bonds > 4 {
                return Err(Error::Invalid(
                    "the shape-preserving relaxation needs the legacy repulsion to reach pairs four bonds apart (polish.repel_bonds <= 4)".into(),
                ));
            }
            if r.well > 0.0
                && !(r.well_width >= 1e-3
                    && r.well_width <= 10.0
                    && r.well <= 1e6
                    && r.well_centre <= 50.0)
            {
                return Err(Error::Invalid(
                    "the well of the relax block needs a width of 1e-3 to 10 A, a depth up to 1e6 and a centre up to 50 A".into(),
                ));
            }
            if let Some(bad) = r
                .contact_floors
                .keys()
                .find(|k| !["CC", "CP", "DD", "DA", "AA"].contains(&k.as_str()))
            {
                return Err(Error::Invalid(format!(
                    "the relax block has a floor for an unknown pair class {bad:?}"
                )));
            }
        }
        if m.config.head != "mixture" {
            return Err(Error::Invalid(format!(
                "only the mixture head is supported (this model has head {:?})",
                m.config.head
            )));
        }
        if m.elements.len() > ELEMENTS.len()
            || m.elements
                .iter()
                .zip(ELEMENTS)
                .any(|(a, b)| a.as_str() != b)
        {
            return Err(Error::Invalid(format!(
                "checkpoint element table {:?} is not a prefix of {:?}",
                m.elements, ELEMENTS
            )));
        }
        let c = &m.config;
        if c.dim % c.heads != 0 || c.slot_dim % m.constants.head_dim_slots != 0 {
            return Err(Error::Invalid(
                "model width is not divisible by the number of heads".into(),
            ));
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelMeta;

    const VOCAB: &str = r#""vocab": {"atom_names": ["<pad>", "<unk>", "C1"], "residues": ["<pad>", "<unk>"], "link_codes": ["<pad>", "<unk>"]}"#;

    fn v8() -> String {
        format!(
            r#"{{"config": {{"n_elements": 8, "n_atom_names": 3, "n_residues": 2, "n_link_codes": 2, "dim": 8, "depth": 1, "heads": 2,
               "pair_dim": 4, "rbf_bins": 4, "rbf_max": 20.0, "ff_mult": 2, "torsion_freqs": 2}}, {VOCAB}, "elements": ["<pad>", "<unk>", "C"]}}"#
        )
    }

    fn v9() -> String {
        format!(
            r#"{{"kind": "tree", "config": {{"n_elements": 8, "n_atom_names": 3, "n_residues": 2, "n_link_codes": 2, "dim": 8,
               "pair_dim": 4, "heads": 2, "ff_mult": 2, "enc_depth": 1, "dec_depth": 1, "slot_dim": 8, "slot_depth": 1,
               "mixtures": 2, "head": "mixture"}}, {VOCAB}, "elements": ["<pad>", "<unk>", "C"]}}"#
        )
    }

    #[test]
    fn the_kind_field_tells_the_generations_apart() {
        assert_eq!(ModelKind::of_json(&v8()).unwrap(), ModelKind::Flow); // no kind: GlycoFlow (flow)
        assert_eq!(ModelKind::of_json(&v9()).unwrap(), ModelKind::Tree);
        assert!(ModelKind::of_json(r#"{"kind": "other"}"#).is_err());
        // each loader refuses the other's file with a message that names the right one
        assert!(ModelMeta::from_json_str(&v8()).is_ok());
        let e = ModelMeta::from_json_str(&v9()).unwrap_err().to_string();
        assert!(e.contains("TreeModel"), "{e}");
        assert!(TreeMeta::from_json_str(&v9()).is_ok());
        let e = TreeMeta::from_json_str(&v8()).unwrap_err().to_string();
        assert!(e.contains("not a GlycoFlow-Tree"), "{e}");
        // constants and settings default to the reference's values
        let m = TreeMeta::from_json_str(&v9()).unwrap();
        assert_eq!(
            (
                m.constants.angle_mean,
                m.constants.pucker_scale,
                m.polish.steps
            ),
            (2.03, 0.35, 300)
        );
    }

    #[test]
    fn the_relaxation_takes_its_radii_and_margin_from_the_validity_check() {
        use crate::quality::{vdw_radius, TARGET};
        // defaults are the quality module's
        assert_eq!(PolishSettings::default().vdw_margin, TARGET as f32);
        let with = |polish: &str| {
            v9().replacen(
                r#""kind": "tree","#,
                &format!(r#""kind": "tree", "polish": {polish},"#),
                1,
            )
        };
        let ok = TreeMeta::from_json_str(&with(
            r#"{"vdw_margin": 0.45, "radii": {"C": 1.7, "O": 1.52, "H": 1.2}}"#,
        ))
        .unwrap();
        assert_eq!(
            (ok.polish.w_rep, ok.polish.repel_bonds, ok.polish.steps),
            (100.0, 3, 300)
        );
        assert_eq!(ok.polish.radii["O"], vdw_radius("O") as f32);
        // a radius that differs from the validity check's is refused, and so is the earlier uniform-floor setting
        let e = TreeMeta::from_json_str(&with(r#"{"vdw_margin": 0.45, "radii": {"C": 1.8}}"#))
            .unwrap_err()
            .to_string();
        assert!(e.contains("not the validity check's"), "{e}");
        let e = TreeMeta::from_json_str(&with(r#"{"floor": 2.8, "w_rep": 30.0}"#))
            .unwrap_err()
            .to_string();
        assert!(e.contains("export it again"), "{e}");
    }
}
