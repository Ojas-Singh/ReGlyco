//! The chair of a sugar that is C-linked to tryptophan.
//!
//! The alpha-D-mannose on Trp CD1 is in the 1C4 chair in crystals, with the bulky indole
//! equatorial: 59 of the 64 alpha sites of PDB entries up to 2.5 A (11 of 12 entries). The free
//! alpha-D-mannose of a GlycoShape ensemble is in 4C1, with its C1 bond axial.
//!
//! Natural C-mannose is that one sugar, and the crystals show nothing else. A longer glycan keeps
//! the ring it was simulated with: in the other chair its branches at C3 and C6 are axial and run
//! into each other.

use glysys::{AtomId, Structure, Vec3};
use reglyco_core::{EnsembleConformer, Result};

use crate::{
    add, cross, dot, glycan_attachment_atom_name, glycan_root, normalize, scale, subtract,
};

/// |cos| of the angle between a bond and the ring normal above which the bond is axial.
const AXIAL: f64 = 0.6;

/// Give a single sugar on Trp the chair with its bond to the protein equatorial. Longer glycans
/// and other residues keep what the ensemble has.
pub fn set_root_chair(conformers: &mut [EnsembleConformer], residue_name: &str) -> Result<()> {
    if !matches!(
        residue_name.trim().to_ascii_uppercase().as_str(),
        "TRP" | "TRC"
    ) {
        return Ok(());
    }
    for conformer in conformers {
        let sugars = conformer
            .structure
            .residues()
            .into_iter()
            .filter(|residue| residue.name.trim() != "ROH")
            .count();
        if sugars != 1 {
            continue;
        }
        make_anomeric_bond_equatorial(&mut conformer.structure)?;
    }
    Ok(())
}

/// Put the root ring into its other chair when that makes the bond at the anomeric carbon
/// equatorial. Returns whether the ring was flipped.
///
/// The six ring atoms are mirrored through their mean plane, which inverts every ring carbon, and
/// the two substituents of each carbon exchange their (mirrored) directions, which restores the
/// configuration. What lies beyond a substituent follows rigidly and keeps its torsion about the
/// bond to the ring. A root that is not a six-membered aldose in a chair is left alone.
pub fn make_anomeric_bond_equatorial(glycan: &mut Structure) -> Result<bool> {
    let root = glycan_root(glycan)?;
    if glycan_attachment_atom_name(glycan, &root) != "C1" {
        return Ok(false);
    }
    let atoms = glycan.atoms();
    let index_of = |name: &str| {
        let id = glycan.find_atom(&root, name)?;
        atoms.iter().position(|atom| atom.id == id)
    };
    let Some(ring) = ["O5", "C1", "C2", "C3", "C4", "C5"]
        .into_iter()
        .map(index_of)
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(false);
    };
    let hydrogen = atoms
        .iter()
        .map(|atom| atom.name.trim_start_matches(|c: char| c.is_ascii_digit()))
        .map(|name| name.starts_with('H'))
        .collect::<Vec<_>>();
    let old = atoms.iter().map(|atom| atom.position).collect::<Vec<_>>();
    // Conformers come without bond records: the distances of a clean glycan are unambiguous.
    let mut neighbors = vec![Vec::new(); old.len()];
    for a in 0..old.len() {
        for b in a + 1..old.len() {
            let limit = match (hydrogen[a], hydrogen[b]) {
                (true, true) => continue,
                (false, false) => 1.9,
                _ => 1.3,
            };
            let d = subtract(old[a], old[b]);
            if dot(d, d) < limit * limit {
                neighbors[a].push(b);
                neighbors[b].push(a);
            }
        }
    }
    let in_ring = |index: usize| ring.contains(&index);
    let closed = (0..6).all(|k| neighbors[ring[k]].contains(&ring[(k + 1) % 6]));
    if !closed {
        return Ok(false);
    }

    let centre = scale(
        ring.iter().fold(ZERO, |sum, &i| add(sum, old[i])),
        1.0 / 6.0,
    );
    let mut normal = ZERO;
    for k in 0..6 {
        normal = add(
            normal,
            cross(
                subtract(old[ring[k]], centre),
                subtract(old[ring[(k + 1) % 6]], centre),
            ),
        );
    }
    let normal = normalize(normal)?;
    let height = |k: usize| dot(subtract(old[ring[k]], centre), normal);
    if !(0..6).all(|k| height(k) * height((k + 1) % 6) < 0.0) {
        return Ok(false); // a boat or a skew boat
    }

    // Both exocyclic directions of every ring carbon; the one of an absent substituent (an
    // implicit hydrogen, a leaving group that was removed) completes the tetrahedron.
    let mut substituents = Vec::with_capacity(5);
    for &carbon in &ring[1..] {
        let exo = neighbors[carbon]
            .iter()
            .copied()
            .filter(|&i| !in_ring(i))
            .collect::<Vec<_>>();
        if exo.is_empty() || exo.len() > 2 {
            return Ok(false);
        }
        let mut directions = Vec::with_capacity(2);
        for &i in &exo {
            directions.push(normalize(subtract(old[i], old[carbon]))?);
        }
        if directions.len() == 1 {
            let mut sum = directions[0];
            for &i in neighbors[carbon].iter().filter(|&&i| in_ring(i)) {
                sum = add(sum, normalize(subtract(old[i], old[carbon]))?);
            }
            directions.push(normalize(scale(sum, -1.0))?);
        }
        substituents.push((carbon, exo, directions));
    }
    let (_, exo, directions) = &substituents[0];
    let Some(bond) = (match exo.as_slice() {
        [first, second] => match (hydrogen[*first], hydrogen[*second]) {
            (false, true) => Some(directions[0]),
            (true, false) => Some(directions[1]),
            _ => None,
        },
        [only] if hydrogen[*only] => Some(directions[1]),
        [_] => Some(directions[0]),
        _ => None,
    }) else {
        return Ok(false);
    };
    if dot(bond, normal).abs() < AXIAL {
        return Ok(false);
    }

    let mirror = |v: Vec3| subtract(v, scale(normal, 2.0 * dot(v, normal)));
    let mut new = old.clone();
    for &i in &ring {
        new[i] = add(centre, mirror(subtract(old[i], centre)));
    }
    for (carbon, exo, directions) in &substituents {
        let towards = neighbors[*carbon]
            .iter()
            .copied()
            .find(|&i| in_ring(i))
            .expect("a ring atom has ring neighbors");
        for (slot, &first) in exo.iter().enumerate() {
            let bond = subtract(old[first], old[*carbon]);
            let length = dot(bond, bond).sqrt();
            new[first] = add(new[*carbon], scale(mirror(directions[1 - slot]), length));
            let from = frame(bond, subtract(old[towards], old[*carbon]))?;
            let to = frame(
                subtract(new[first], new[*carbon]),
                subtract(new[towards], new[*carbon]),
            )?;
            let mut stack = vec![first];
            let mut seen = vec![false; old.len()];
            seen[*carbon] = true;
            seen[first] = true;
            while let Some(atom) = stack.pop() {
                for &next in &neighbors[atom] {
                    if seen[next] || in_ring(next) {
                        continue;
                    }
                    seen[next] = true;
                    let offset = subtract(old[next], old[first]);
                    let mut moved = new[first];
                    for axis in 0..3 {
                        moved = add(moved, scale(to[axis], dot(offset, from[axis])));
                    }
                    new[next] = moved;
                    stack.push(next);
                }
            }
        }
    }
    let positions: Vec<(AtomId, Vec3)> = atoms.iter().map(|atom| atom.id).zip(new).collect();
    glycan.set_atom_positions(positions)?;
    Ok(true)
}

const ZERO: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

/// Orthonormal axes with the first along `axis` and the second towards `towards`.
fn frame(axis: Vec3, towards: Vec3) -> Result<[Vec3; 3]> {
    let first = normalize(axis)?;
    let second = normalize(subtract(towards, scale(first, dot(towards, first))))?;
    Ok([first, second, cross(first, second)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use glysys::{BuildOptions, read_pdb_str};

    /// A conformer of GlycoShape's free alpha-D-mannose (GS00914, Level 1, with its ROH).
    const MANNOSE: &str = include_str!("../test-data/gs00914_alpha.pdb");

    fn mannose() -> Structure {
        read_pdb_str(MANNOSE, &BuildOptions::default()).unwrap()
    }

    fn position(glycan: &Structure, residue: &str, name: &str) -> Vec3 {
        glycan
            .atoms()
            .into_iter()
            .find(|atom| atom.residue_name == residue && atom.name == name)
            .unwrap()
            .position
    }

    fn distance(a: Vec3, b: Vec3) -> f64 {
        dot(subtract(a, b), subtract(a, b)).sqrt()
    }

    fn torsion(glycan: &Structure, names: [&str; 4]) -> f64 {
        let [a, b, c, d] = names.map(|name| position(glycan, "MAN", name));
        let axis = normalize(subtract(c, b)).unwrap();
        let first = subtract(subtract(a, b), scale(axis, dot(subtract(a, b), axis)));
        let last = subtract(subtract(d, c), scale(axis, dot(subtract(d, c), axis)));
        dot(cross(axis, first), last)
            .atan2(dot(first, last))
            .to_degrees()
    }

    /// Sign of the configuration of `centre` with the neighbors in this order.
    fn chirality(glycan: &Structure, centre: &str, neighbors: [(&str, &str); 3]) -> bool {
        let origin = position(glycan, "MAN", centre);
        let [a, b, c] =
            neighbors.map(|(residue, name)| subtract(position(glycan, residue, name), origin));
        dot(a, cross(b, c)) > 0.0
    }

    #[test]
    fn mannose_goes_to_the_other_chair_and_keeps_every_configuration() {
        let before = mannose();
        let mut after = mannose();
        assert!(make_anomeric_bond_equatorial(&mut after).unwrap());
        // 4C1 has C1-C2-C3-C4 and C3-C4-C5-O5 near -55 degrees, 1C4 near +55.
        for ring in [["C1", "C2", "C3", "C4"], ["C3", "C4", "C5", "O5"]] {
            assert!(torsion(&before, ring) < -35.0);
            assert!((torsion(&before, ring) + torsion(&after, ring)).abs() < 1.0e-2);
        }
        for (centre, neighbors) in [
            ("C1", [("ROH", "O1"), ("MAN", "O5"), ("MAN", "C2")]),
            ("C2", [("MAN", "O2"), ("MAN", "C1"), ("MAN", "C3")]),
            ("C3", [("MAN", "O3"), ("MAN", "C2"), ("MAN", "C4")]),
            ("C4", [("MAN", "O4"), ("MAN", "C3"), ("MAN", "C5")]),
            ("C5", [("MAN", "C6"), ("MAN", "C4"), ("MAN", "O5")]),
        ] {
            assert_eq!(
                chirality(&before, centre, neighbors),
                chirality(&after, centre, neighbors),
                "{centre}"
            );
        }
        // Bonds keep their lengths, and no two atoms that are not bonded come close.
        let (old, new) = (before.atoms(), after.atoms());
        for i in 0..old.len() {
            for j in i + 1..old.len() {
                let d = distance(old[i].position, old[j].position);
                let moved = distance(new[i].position, new[j].position);
                if d < 1.6 {
                    assert!(
                        (d - moved).abs() < 1.0e-2,
                        "{} {}",
                        old[i].name,
                        old[j].name
                    );
                } else {
                    assert!(moved > 1.6, "{} {} {moved}", old[i].name, old[j].name);
                }
            }
        }
        // Equatorial now: nothing more to do.
        assert!(!make_anomeric_bond_equatorial(&mut after).unwrap());
    }

    #[test]
    fn works_without_the_leaving_group() {
        let mut glycan = mannose();
        glycan.remove_residues_named(&["ROH"]);
        assert!(make_anomeric_bond_equatorial(&mut glycan).unwrap());
        assert!(torsion(&glycan, ["C1", "C2", "C3", "C4"]) > 35.0);
    }

    #[test]
    fn only_tryptophan_changes_the_chair() {
        let conformer = || EnsembleConformer {
            id: "m".into(),
            structure: mannose(),
            cluster_index: 0,
            cluster_weight: 1.0,
            main_cluster: None,
            anomer: reglyco_core::Anomer::Alpha,
            linkage_anchor: None,
            priors: Default::default(),
        };
        for (residue, flips) in [("SER", false), ("ASN", false), ("trp", true)] {
            let mut conformers = [conformer()];
            set_root_chair(&mut conformers, residue).unwrap();
            let torsion = torsion(&conformers[0].structure, ["C1", "C2", "C3", "C4"]);
            assert_eq!(torsion > 0.0, flips, "{residue}");
        }
    }
}
