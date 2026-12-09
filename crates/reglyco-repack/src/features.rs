//! Sixteen terms per candidate pose against the pocket: where the packer
//! would put the side chain, what the refit says, clashes, hydrogen bonds,
//! stacking and contacts. The pocket is the packed protein without the
//! sugar; nothing in it moves.

use crate::geometry::{V3, add, cross, distance, dot, plane_normal, scale, sub, unit};
use crate::glyco::{ROOT, root_index};
use crate::grid::{Pose, well_of};
use crate::packer::{PackerAnchor, mixture_log_density};
use crate::pocket::Pocket;
use crate::prior::Prior;

/// The terms, in the order of a [`Terms`] row.
pub const NAMES: [&str; 16] = [
    "packer_chi1",
    "packer_2nd",
    "packer_2nd_flip",
    "bb_prior",
    "link_prior",
    "hard_clash",
    "soft_clash",
    "exit_clash",
    "asn_hbond",
    "sugar_hbond",
    "unsat",
    "ch_pi",
    "contacts",
    "chi1_x_clash",
    "chi1_x_bb",
    "sqrt_clash",
];

pub type Terms = [f64; 16];

/// Concentration of the bump around the packer's rotamer when it gave no density.
const KAPPA_PACKER: f64 = 4.0;

fn radius(atom_name: &str) -> f64 {
    match atom_name.chars().next() {
        Some('C') => 1.70,
        Some('N') => 1.55,
        Some('O') => 1.52,
        Some('S') => 1.80,
        _ => 1.7,
    }
}

fn listed(table: &[(&str, &[&str])], amino_acid: &str, atom: &str) -> bool {
    table
        .iter()
        .any(|(aa, atoms)| *aa == amino_acid && atoms.contains(&atom))
}

/// Flexible ends: a clash with them costs less, since they can move away.
const FLEXIBLE: [(&str, &[&str]); 5] = [
    ("LYS", &["CG", "CD", "CE", "NZ"]),
    ("ARG", &["CG", "CD", "NE", "CZ", "NH1", "NH2"]),
    ("GLU", &["CG", "CD", "OE1", "OE2"]),
    ("GLN", &["CG", "CD", "OE1", "NE2"]),
    ("MET", &["CG", "SD", "CE"]),
];
const DONORS: [(&str, &[&str]); 9] = [
    ("ARG", &["NE", "NH1", "NH2"]),
    ("LYS", &["NZ"]),
    ("ASN", &["ND2"]),
    ("GLN", &["NE2"]),
    ("HIS", &["ND1", "NE2"]),
    ("SER", &["OG"]),
    ("THR", &["OG1"]),
    ("TYR", &["OH"]),
    ("TRP", &["NE1"]),
];
const ACCEPTORS: [(&str, &[&str]); 8] = [
    ("ASP", &["OD1", "OD2"]),
    ("GLU", &["OE1", "OE2"]),
    ("ASN", &["OD1"]),
    ("GLN", &["OE1"]),
    ("SER", &["OG"]),
    ("THR", &["OG1"]),
    ("TYR", &["OH"]),
    ("HIS", &["ND1", "NE2"]),
];
const RINGS: [(&str, &[&str]); 5] = [
    ("PHE", &["CG", "CD1", "CD2", "CE1", "CE2", "CZ"]),
    ("TYR", &["CG", "CD1", "CD2", "CE1", "CE2", "CZ"]),
    ("HIS", &["CG", "ND1", "CD2", "CE1", "NE2"]),
    ("TRP", &["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"]),
    ("TRP", &["CG", "CD1", "CD2", "NE1", "CE2"]),
];

struct ProteinAtom {
    at: V3,
    radius: f64,
    soft: bool,
    donor: bool,
    acceptor: bool,
}

/// Atoms of every residue but the anchor, and the aromatic rings among them.
fn protein_atoms(pocket: &Pocket) -> (Vec<ProteinAtom>, Vec<(V3, V3)>) {
    let mut atoms = Vec::new();
    let mut rings = Vec::new();
    for residue in pocket.residues.iter().skip(1) {
        let aa = residue.amino_acid.as_str();
        for (slot, name) in ["N", "CA", "C", "O", "CB"].iter().enumerate() {
            // A glycine's CB is the virtual one the pocket is ordered by, not an atom.
            if *name == "CB" && aa == "GLY" {
                continue;
            }
            if let Some(at) = residue.backbone[slot] {
                atoms.push(ProteinAtom {
                    at,
                    radius: radius(name),
                    soft: false,
                    donor: *name == "N" && aa != "PRO",
                    acceptor: *name == "O",
                });
            }
        }
        for (name, at) in &residue.side_chain {
            atoms.push(ProteinAtom {
                at: *at,
                radius: radius(name),
                soft: listed(&FLEXIBLE, aa, name),
                donor: listed(&DONORS, aa, name),
                acceptor: listed(&ACCEPTORS, aa, name),
            });
        }
        for (_, ring) in RINGS.iter().filter(|(name, _)| *name == aa) {
            let points = ring
                .iter()
                .map(|name| {
                    residue
                        .side_chain
                        .iter()
                        .find(|(n, _)| n == name)
                        .map(|(_, at)| *at)
                })
                .collect::<Option<Vec<_>>>();
            if let Some(points) = points {
                let centre = scale(
                    points.iter().fold([0.0; 3], |sum, p| add(sum, *p)),
                    1.0 / points.len() as f64,
                );
                rings.push((centre, plane_normal(&points)));
            }
        }
    }
    (atoms, rings)
}

fn bell(d: f64, centre: f64, width: f64) -> f64 {
    (-((d - centre) / width).powi(2)).exp()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The terms of every candidate, and its deepest van der Waals overlap with
/// the pocket (Å; the clash readout).
pub fn site_terms(
    pocket: &Pocket,
    poses: &[Pose],
    packer: &PackerAnchor,
    prior: &Prior,
) -> Vec<(Terms, f64)> {
    let (atoms, rings) = protein_atoms(pocket);
    let priors = prior.log_densities(
        pocket.backbone_phi_psi(),
        &poses.iter().map(|pose| pose.free).collect::<Vec<_>>(),
    );
    // Side chain then sugar; `mine_radius` in the same order.
    let names = ["CG", "ND2", "OD1"]
        .iter()
        .chain(ROOT.iter())
        .copied()
        .collect::<Vec<_>>();
    let mine_radius = names.iter().map(|name| radius(name)).collect::<Vec<_>>();
    let sugar_polar = ["O3", "O4", "O6", "O7", "N2"].map(|name| 3 + root_index(name));
    let (o4, c4) = (3 + root_index("O4"), 3 + root_index("C4"));
    let ring = ["C1", "C2", "C3", "C4", "C5", "O5"].map(|name| 3 + root_index(name));
    let (c1, c3, c5) = (
        3 + root_index("C1"),
        3 + root_index("C3"),
        3 + root_index("C5"),
    );

    poses
        .iter()
        .zip(priors)
        .map(|(pose, (bb_prior, link_prior))| {
            let mut out = [0.0f64; 16];
            // 0-2 the packer: log p(χ1), then log p(χ2 | χ1's well). The plain
            // asparagine's χ2 is measured to OD1, the glyco χ2 to ND2: half a
            // turn apart. "flip" is the amide with O and N swapped.
            let (chi1, chi2) = (pose.free[0], pose.free[1]);
            if let Some(probe) = &packer.probe {
                out[0] = mixture_log_density(&probe.chi1, chi1);
                let well = &probe.chi2[well_of(chi1)];
                out[1] = mixture_log_density(well, chi2 - std::f64::consts::PI);
                out[2] = mixture_log_density(well, chi2);
            } else if let Some(input_chi1) = packer.input_chi[0] {
                // No density: a bump at the packer's rotamer.
                out[0] = KAPPA_PACKER * ((chi1 - input_chi1).cos() - 1.0);
                if let Some(input_chi2) = packer.input_chi[1] {
                    out[1] =
                        KAPPA_PACKER * ((chi2 - (input_chi2 + std::f64::consts::PI)).cos() - 1.0);
                    out[2] = KAPPA_PACKER * ((chi2 - input_chi2).cos() - 1.0);
                }
            }
            out[3] = bb_prior;
            out[4] = link_prior;
            if atoms.is_empty() {
                return (out, f64::NEG_INFINITY);
            }
            let mine = pose
                .side
                .iter()
                .chain(pose.root.iter())
                .copied()
                .collect::<Vec<_>>();
            let mut depth = f64::NEG_INFINITY;
            // Distances of every atom of the pose to every atom of the pocket.
            let d = mine
                .iter()
                .map(|at| {
                    atoms
                        .iter()
                        .map(|other| distance(*at, other.at))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            for (a, row) in d.iter().enumerate() {
                for (p, distance) in row.iter().enumerate() {
                    let overlap = mine_radius[a] + atoms[p].radius - distance;
                    depth = depth.max(overlap);
                    let over = (overlap - 0.4).max(0.0).powi(2).min(4.0);
                    out[if atoms[p].soft { 6 } else { 5 }] += over;
                }
            }
            // 7: crowding where the next sugar (β1-4 on O4) would sit.
            let probe = add(mine[o4], scale(unit(sub(mine[o4], mine[c4])), 3.8));
            out[7] = atoms
                .iter()
                .filter(|other| !other.soft)
                .map(|other| (3.6 - distance(probe, other.at)).max(0.0).powi(2))
                .sum();
            // 8, 10: the amide's own partners: OD1 to donors, ND2 to acceptors;
            // a buried polar atom without any partner is unsatisfied.
            for (atom, wants_donor) in [(2usize, true), (1usize, false)] {
                let row = &d[atom];
                out[8] += row
                    .iter()
                    .zip(&atoms)
                    .filter(|(_, other)| {
                        if wants_donor {
                            other.donor
                        } else {
                            other.acceptor
                        }
                    })
                    .map(|(distance, _)| bell(*distance, 2.9, 0.3))
                    .sum::<f64>();
                let crowded = row.iter().filter(|distance| **distance < 4.5).count() >= 10;
                let partnered = row
                    .iter()
                    .zip(&atoms)
                    .any(|(distance, other)| (other.donor || other.acceptor) && *distance < 3.5);
                if crowded && !partnered {
                    out[10] += 1.0;
                }
            }
            // 9: hydrogen bonds of the sugar's polar atoms.
            out[9] = sugar_polar
                .iter()
                .map(|atom| {
                    d[*atom]
                        .iter()
                        .zip(&atoms)
                        .filter(|(_, other)| other.donor || other.acceptor)
                        .map(|(distance, _)| bell(*distance, 2.9, 0.3))
                        .sum::<f64>()
                })
                .sum();
            // 11: an aromatic ring stacked on a face of the sugar.
            if !rings.is_empty() {
                let centre = scale(
                    ring.iter()
                        .fold([0.0; 3], |sum, atom| add(sum, mine[*atom])),
                    1.0 / 6.0,
                );
                let normal = unit(cross(sub(mine[c3], mine[c1]), sub(mine[c5], mine[c1])));
                out[11] = rings
                    .iter()
                    .map(|(ring_centre, ring_normal)| {
                        bell(distance(centre, *ring_centre), 4.25, 0.6)
                            * dot(normal, *ring_normal).abs()
                    })
                    .sum();
            }
            // 12: snug contacts of the sugar that are not clashes.
            out[12] = d[3..]
                .iter()
                .flat_map(|row| row.iter())
                .map(|distance| sigmoid((distance - 3.5) / 0.2) * sigmoid(-(distance - 5.2) / 0.3))
                .sum::<f64>()
                / 10.0;
            out[13] = out[0] * out[5];
            out[14] = out[0] * out[3];
            out[15] = out[5].sqrt();
            (out, depth)
        })
        .collect()
}
