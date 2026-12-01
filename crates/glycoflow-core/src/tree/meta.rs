//! `glycoflow.json` of a v9 (tree) model: network configuration, vocabulary and the constants the Python reference keeps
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
}

fn mixture() -> String {
    "mixture".to_string()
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
        }
    }
}

/// The relaxation of a rebuilt conformer (`scripts/tree_polish.py`, production setting).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolishSettings {
    #[serde(default = "p_steps")]
    pub steps: usize,
    #[serde(default = "p_lr")]
    pub lr: f32,
    #[serde(default = "p_w_rep")]
    pub w_rep: f32,
    /// pairs four or more bonds apart repel below this distance (angstrom)
    #[serde(default = "p_floor")]
    pub floor: f32,
    /// restraint weight of a pair up to two bonds apart / three bonds apart (or in one residue)
    #[serde(default = "p_w_near")]
    pub w_near: f32,
    #[serde(default = "p_w_far")]
    pub w_far: f32,
}

fn p_steps() -> usize {
    300
}
fn p_lr() -> f32 {
    0.02
}
fn p_w_rep() -> f32 {
    30.0
}
fn p_floor() -> f32 {
    2.8
}
fn p_w_near() -> f32 {
    100.0
}
fn p_w_far() -> f32 {
    30.0
}

impl Default for PolishSettings {
    fn default() -> Self {
        Self {
            steps: p_steps(),
            lr: p_lr(),
            w_rep: p_w_rep(),
            floor: p_floor(),
            w_near: p_w_near(),
            w_far: p_w_far(),
        }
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
    #[serde(default)]
    pub library: LibraryRef,
    #[serde(default)]
    pub source: serde_json::Value,
}

impl TreeMeta {
    pub fn from_json_str(s: &str) -> Result<Self> {
        if ModelKind::of_json(s)? != ModelKind::Tree {
            return Err(Error::Invalid(
                "this is not a v9 model (glycoflow.json has no kind \"tree\"); load a v8 model with ModelMeta"
                    .into(),
            ));
        }
        let m: TreeMeta = serde_json::from_str(s)?;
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
        assert_eq!(ModelKind::of_json(&v8()).unwrap(), ModelKind::Flow); // no kind: v8
        assert_eq!(ModelKind::of_json(&v9()).unwrap(), ModelKind::Tree);
        assert!(ModelKind::of_json(r#"{"kind": "other"}"#).is_err());
        // each loader refuses the other's file with a message that names the right one
        assert!(ModelMeta::from_json_str(&v8()).is_ok());
        let e = ModelMeta::from_json_str(&v9()).unwrap_err().to_string();
        assert!(e.contains("TreeModel"), "{e}");
        assert!(TreeMeta::from_json_str(&v9()).is_ok());
        let e = TreeMeta::from_json_str(&v8()).unwrap_err().to_string();
        assert!(e.contains("not a v9"), "{e}");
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
}
