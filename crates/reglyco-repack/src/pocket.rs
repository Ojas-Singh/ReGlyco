//! The anchor and the residues around it, as the scorer sees them.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::geometry::{V3, add, cross, dihedral, distance, scale, sub};

/// Residues whose CB lies within this distance of the anchor's CB are in the pocket (Å).
pub const POCKET_RADIUS: f64 = 12.0;
/// At most this many residues, the anchor included; the nearest are kept.
pub const POCKET_RESIDUES: usize = 48;
/// Sequence offset given to a residue of another chain.
pub const OTHER_CHAIN: i32 = 99;

#[derive(Debug, serde::Deserialize)]
struct Topology {
    amino_acids: Vec<String>,
    modified: BTreeMap<String, String>,
    side_chain_atoms: BTreeMap<String, Vec<String>>,
}

fn topology() -> &'static Topology {
    static TOPOLOGY: OnceLock<Topology> = OnceLock::new();
    TOPOLOGY.get_or_init(|| {
        serde_json::from_str(include_str!("../tables/sidechain_topology.json"))
            .expect("the bundled topology table is valid")
    })
}

/// Side-chain atoms (beyond CB) the scorer knows for an amino acid. Alanine,
/// glycine and proline have none: their side chains are not scored.
pub fn side_chain_atoms(amino_acid: &str) -> &'static [String] {
    topology()
        .side_chain_atoms
        .get(amino_acid)
        .map_or(&[], Vec::as_slice)
}

/// The standard name of a residue (MSE is MET and so on), or `UNK`.
pub fn canonical_name(name: &str) -> &'static str {
    let t = topology();
    let name = t.modified.get(name).map_or(name, String::as_str);
    t.amino_acids
        .iter()
        .find(|aa| aa.as_str() == name)
        .map_or("UNK", String::as_str)
}

/// One residue of a pocket.
#[derive(Debug, Clone, PartialEq)]
pub struct PocketResidue {
    /// Standard three-letter name (`UNK` for anything else).
    pub amino_acid: String,
    /// Sequence offset from the anchor within its chain; [`OTHER_CHAIN`] for another chain.
    pub offset: i32,
    /// N, CA, C, O, CB. A glycine's CB is the virtual one and is not an atom.
    pub backbone: [Option<V3>; 5],
    /// Side-chain atoms beyond CB that the scorer knows, by name.
    pub side_chain: Vec<(String, V3)>,
}

/// The anchor (first) and its neighbours.
#[derive(Debug, Clone, PartialEq)]
pub struct Pocket {
    pub residues: Vec<PocketResidue>,
}

/// A residue of the input structure, for [`Pocket::build`].
#[derive(Debug, Clone)]
pub struct SourceResidue {
    pub name: String,
    pub same_chain: bool,
    /// Position in the chain minus the anchor's (only read when `same_chain`).
    pub offset: i32,
    /// Heavy atoms by name.
    pub atoms: Vec<(String, V3)>,
}

/// The CB an amino acid would have, from its N, CA and C.
pub fn virtual_cb(n: V3, ca: V3, c: V3) -> V3 {
    let (b, cv) = (sub(ca, n), sub(c, ca));
    add(
        add(scale(cross(b, cv), -0.58273431), scale(b, 0.56802827)),
        add(scale(cv, -0.54067466), ca),
    )
}

impl Pocket {
    /// The pocket of an anchor: `anchor` holds its N, CA, C, O and CB (side
    /// chain not needed), `others` every other amino acid of the structure.
    /// Kept are the residues with N, CA and C whose CB (virtual for glycine)
    /// is within [`POCKET_RADIUS`] of the anchor's CB, nearest first, up to
    /// [`POCKET_RESIDUES`].
    pub fn build(anchor: &SourceResidue, others: &[SourceResidue]) -> Option<Pocket> {
        let atom = |residue: &SourceResidue, name: &str| {
            residue
                .atoms
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, at)| *at)
        };
        let origin = atom(anchor, "CB")?;
        let convert = |residue: &SourceResidue, offset: i32| -> Option<(PocketResidue, V3)> {
            let (n, ca, c) = (
                atom(residue, "N")?,
                atom(residue, "CA")?,
                atom(residue, "C")?,
            );
            let cb = atom(residue, "CB").unwrap_or_else(|| virtual_cb(n, ca, c));
            let amino_acid = canonical_name(&residue.name);
            Some((
                PocketResidue {
                    amino_acid: amino_acid.to_string(),
                    offset,
                    backbone: [Some(n), Some(ca), Some(c), atom(residue, "O"), Some(cb)],
                    side_chain: side_chain_atoms(amino_acid)
                        .iter()
                        .filter_map(|name| atom(residue, name).map(|at| (name.clone(), at)))
                        .collect(),
                },
                cb,
            ))
        };
        let (anchor_residue, _) = convert(anchor, 0)?;
        let mut near = others
            .iter()
            .filter_map(|residue| {
                let offset = if residue.same_chain {
                    residue.offset.clamp(-OTHER_CHAIN, OTHER_CHAIN)
                } else {
                    OTHER_CHAIN
                };
                let (converted, cb) = convert(residue, offset)?;
                let d = distance(cb, origin);
                (d <= POCKET_RADIUS).then_some((d, converted))
            })
            .collect::<Vec<_>>();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(POCKET_RESIDUES - 1);
        let mut residues = vec![anchor_residue];
        residues.extend(near.into_iter().map(|(_, residue)| residue));
        Some(Pocket { residues })
    }

    /// N, CA, CB of the anchor: what a candidate is built on.
    pub fn anchor(&self) -> Option<[V3; 3]> {
        let bb = &self.residues.first()?.backbone;
        Some([bb[0]?, bb[1]?, bb[4]?])
    }

    /// Backbone φ and ψ of the anchor, from the residues before and after it
    /// in its chain (`None` at a chain end).
    pub fn backbone_phi_psi(&self) -> [Option<f64>; 2] {
        let Some(anchor) = self.residues.first() else {
            return [None, None];
        };
        let [Some(n), Some(ca), Some(c), ..] = anchor.backbone else {
            return [None, None];
        };
        let neighbour = |offset: i32, atom: usize| {
            self.residues
                .iter()
                .skip(1)
                .find(|residue| residue.offset == offset)
                .and_then(|residue| residue.backbone[atom])
        };
        [
            neighbour(-1, 2).map(|previous_c| dihedral(previous_c, n, ca, c)),
            neighbour(1, 0).map(|next_n| dihedral(n, ca, c, next_n)),
        ]
    }
}
