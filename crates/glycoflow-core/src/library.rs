//! Residue library (`glycoflow/resources/residue_library.json`, `builder.ResidueLibrary`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// One heavy-atom residue template. For non-root residues `anchor` is the atom bonded to the
/// parent oxygen, and `virtual_ox` / `virtual_cx` are where the parent's Ox and Cx sat.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResidueTemplate {
    pub atoms: Vec<String>,
    pub elements: Vec<String>,
    pub coords: Vec<[f64; 3]>,
    pub bonds: Vec<[usize; 2]>,
    #[serde(default)]
    pub anchor: Option<String>,
    #[serde(default)]
    pub virtual_ox: Option<[f64; 3]>,
    #[serde(default)]
    pub virtual_cx: Option<[f64; 3]>,
    /// For an aglycone carrying a heavy atom of its own (a methyl glycoside): the angle, in degrees,
    /// that atom makes at the glycosidic oxygen with the anomeric carbon. Without it the aglycone is
    /// only translated into place and the extra atom lands wherever the template happened to lie.
    #[serde(default)]
    pub anchor_angle: Option<f64>,
}

impl ResidueTemplate {
    /// Index of the first atom called `name` (Python `list.index`).
    pub fn atom_index(&self, name: &str) -> Option<usize> {
        self.atoms.iter().position(|a| a == name)
    }
}

/// A ring-pucker state of a residue code: endocyclic sign pattern, MD population, template.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PuckerState {
    pub sig: i64,
    pub pop: f64,
    pub template: ResidueTemplate,
}

/// Sequence-token -> residue-code maps and one 3D template per residue code.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResidueLibrary {
    /// "DGlcpNAc|b" -> "YB"
    pub token_codes: BTreeMap<String, String>,
    /// "3S" -> "SO3"
    pub mod_codes: BTreeMap<String, String>,
    /// residue code -> template
    pub templates: BTreeMap<String, ResidueTemplate>,
    /// "O3|O6" -> "V"
    #[serde(default)]
    pub prefix_codes: BTreeMap<String, String>,
    /// residue code -> pucker states (most populated first)
    #[serde(default)]
    pub pucker_states: BTreeMap<String, Vec<PuckerState>>,
}

/// The GLYCAM `OME` methyl aglycone (heavy atoms; GlySys adds the methyl hydrogens), for libraries learned from MD, which
/// only simulated free reducing ends (`ROH`). The coordinates are the residue's own internal coordinates in
/// GLYCAM_06j-1.prep (O-CH3 1.399 A) and `anchor_angle` its Cg-Os-Cg angle (GLYCAM_06j.dat, 111.60 deg); the torsion about
/// C1-O1 is a rotatable torsion that the sampler sets. The oxygen is called O1, as in ROH, which the model's vocabulary
/// knows. Same template as `glycoflow.aglycone.ome_template` in the Python package.
pub fn ome_template() -> ResidueTemplate {
    ResidueTemplate {
        atoms: vec![String::from("O1"), String::from("CH3")],
        elements: vec![String::from("O"), String::from("C")],
        coords: vec![
            [3.35269771123988, -3.098047595835431, -5.911202165552929],
            [3.201385004815876, -1.9246971850014756, -6.657897738239973],
        ],
        bonds: vec![[0, 1]],
        anchor: None,
        virtual_ox: None,
        virtual_cx: None,
        anchor_angle: Some(111.60),
    }
}

impl ResidueLibrary {
    pub fn from_json_str(s: &str) -> Result<Self> {
        Ok(serde_json::from_str::<Self>(s)?.with_extra_aglycones())
    }

    pub fn from_json_slice(b: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice::<Self>(b)?.with_extra_aglycones())
    }

    /// Add the aglycone templates the MD library lacks (`OME`); a library that has one keeps its own.
    pub fn with_extra_aglycones(mut self) -> Self {
        self.templates
            .entry(String::from("OME"))
            .or_insert_with(ome_template);
        self
    }

    /// Pucker states of a residue code (empty when the code has a single state).
    pub fn states(&self, code: &str) -> &[PuckerState] {
        self.pucker_states
            .get(code)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"{"token_codes": {}, "mod_codes": {}, "templates": {"ROH": {"atoms": ["O1"], "elements": ["O"], "coords": [[0, 0, 0]], "bonds": []}}}"#;

    #[test]
    fn a_library_without_a_methyl_aglycone_gets_the_glycam_one() {
        let lib = ResidueLibrary::from_json_str(MINIMAL).unwrap();
        let ome = &lib.templates["OME"];
        assert_eq!(ome.atoms, ["O1", "CH3"]);
        assert_eq!(ome.anchor_angle, Some(111.60));
        let (a, b) = (ome.coords[0], ome.coords[1]);
        let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        assert!((d - 1.399).abs() < 1.0e-6, "O-CH3 {d}");
        // ROH is untouched
        assert!(lib.templates["ROH"].anchor_angle.is_none());
        assert_eq!(lib.templates["ROH"].atoms, ["O1"]);
    }
}
