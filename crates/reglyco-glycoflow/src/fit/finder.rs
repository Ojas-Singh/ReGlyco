//! The deposited glycan of a site as the recipe reads it: deposits as they are. A link stretched
//! to 2.7 A (the nearest sugar is the root) and a second glycan at the link atom (the nearest is
//! the root, the others are duplicates) are read, where the strict reading of
//! [`crate::site::deposited_glycan`] finds no glycan or fails.

use glysys::{ResidueId, Structure};

use crate::anchor::anchor;
use crate::error::Result;
use crate::site::{
    DepositedGlycan, STRETCHED_LINK, deposited_glycan, deposited_glycan_with, glycam_of,
};

/// The deposited glycan at `residue`, read leniently (see the module). None: no sugar within
/// 2.7 A of the link atom.
pub fn find_deposited_glycan(
    structure: &Structure,
    residue: &ResidueId,
) -> Result<Option<DepositedGlycan>> {
    deposited_glycan_with(structure, residue, true)
}

/// A glycosylation site of a model: the residue that carries a deposited glycan.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FoundSite {
    pub chain: String,
    pub number: i32,
    pub insertion_code: Option<char>,
    /// the anchor residue (`ASN`, `SER`, `THR`, `TRP`, `TYR`, `HYP`, `HYL`, `CYS`)
    pub residue_name: String,
    /// residues of the deposited glycan, and its GLYCAM sequence (None where it cannot be written)
    pub residues: usize,
    pub sequence: Option<String>,
    /// found only by the lenient reading: a stretched link, or a second glycan at the link atom
    pub lenient_only: bool,
    /// residues of other glycans deposited at the same link atom
    pub duplicates: usize,
}

impl FoundSite {
    /// The site as `CHAIN:NUM` (with the insertion code), as `fit::parse_site` reads it.
    pub fn label(&self) -> String {
        format!(
            "{}:{}{}",
            self.chain,
            self.number,
            self.insertion_code.map(String::from).unwrap_or_default()
        )
    }
}

/// Every glycosylation site of a model, read leniently, in the order of the model. Only residues
/// with a sugar within 2.7 A of their link atom are read, so a model of ten thousand residues is
/// one pass over its sugars.
pub fn find_sites(structure: &Structure) -> Vec<FoundSite> {
    let residues = structure.residues();
    let anomeric: Vec<[f64; 3]> = residues
        .iter()
        .filter_map(|r| {
            let (_, _, cpos) = glycam_of(&r.name)?;
            let id = structure.find_atom(&r.id, &format!("C{cpos}"))?;
            let p = structure.atom_position(id)?;
            Some([p.x, p.y, p.z])
        })
        .collect();
    if anomeric.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for r in &residues {
        let Some(a) = anchor(&r.name) else { continue };
        let Some(link) = structure
            .find_atom(&r.id, a.atoms[2])
            .and_then(|id| structure.atom_position(id))
        else {
            continue;
        };
        let near = anomeric.iter().any(|c| {
            ((c[0] - link.x).powi(2) + (c[1] - link.y).powi(2) + (c[2] - link.z).powi(2)).sqrt()
                < STRETCHED_LINK
        });
        if !near {
            continue;
        }
        let Ok(Some(glycan)) = find_deposited_glycan(structure, &r.id) else {
            continue;
        };
        let strict = matches!(deposited_glycan(structure, &r.id), Ok(Some(_)));
        out.push(FoundSite {
            chain: r.id.chain.clone(),
            number: r.id.number,
            insertion_code: r.id.insertion_code,
            residue_name: r.name.clone(),
            residues: glycan.residues.len(),
            sequence: glycan.glycam_sequence().ok(),
            lenient_only: !strict,
            duplicates: glycan.duplicates.len(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glysys::{BuildOptions, read_pdb_str};

    /// 4KU1 A:297 (Asn and its glycan, chain C): the link is deposited at 1.90 A, which the strict
    /// reading (a bond under 1.9 A) does not take for a link.
    #[test]
    fn the_stretched_link_of_4ku1_is_found() {
        let options = BuildOptions {
            lone_residues: true,
            add_water: false,
            add_ions: false,
            ..BuildOptions::default()
        };
        let structure = read_pdb_str(include_str!("../../tests/data/4ku1_a297.pdb"), &options)
            .expect("4KU1 excerpt");
        let site = ResidueId {
            chain: "A".into(),
            number: 297,
            insertion_code: None,
        };
        assert!(matches!(deposited_glycan(&structure, &site), Ok(None)));
        let glycan = find_deposited_glycan(&structure, &site)
            .unwrap()
            .expect("lenient reading finds the glycan");
        assert!(glycan.residues.len() >= 8);
        let sites = find_sites(&structure);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].label(), "A:297");
        assert_eq!(sites[0].residue_name, "ASN");
        assert!(sites[0].lenient_only);
        assert!(
            sites[0]
                .sequence
                .as_deref()
                .is_some_and(|s| s.contains("DGlcpNAc"))
        );
    }
}
