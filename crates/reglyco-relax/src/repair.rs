//! Repair of N-glycans that are already attached to a protein.
//!
//! A co-folded or deposited model can carry glycans in about the right place
//! with the wrong chemistry: atoms of the first sugar inside the protein, a
//! twisted Asn–GlcNAc amide, a short N–C1 bond. Repair keeps the pose and
//! corrects the chemistry. For each site it takes the protein within
//! [`RepairOptions::crop_radius`] of the anchor, parameterizes it with the
//! site's glycan (ff14SB + GLYCAM06j), and minimizes the OBC2 energy over the
//! glycan, the anchor's side chain and the side chains around them. Every
//! free heavy atom is tethered to where it started, and the amide is
//! restrained to planar, so atoms move only as far as the chemistry needs.
//!
//! This is "Mode B" of GlycoRepack. The defaults are that protocol's frozen
//! values; `docs/repair.md` holds the comparison with its reference
//! implementation.

use std::collections::{BTreeMap, BTreeSet};

use glysys::{
    AtomId, BuildOptions, ParameterizedSystem, ResidueId, Structure, SystemBuilder, Vec3,
};
use glysys_energy::{AtomSelection, EnergyEvaluator, EnergyOptions, Obc2Options};
use glysys_opt::{DifferentiableObjective, LbfgsConfig, lbfgs_minimize_with_progress};

use crate::{RelaxError, is_glycan_residue_name};

/// Overlap of two van der Waals spheres, in Å, above which a contact is a
/// severe clash.
pub const SEVERE_CLASH_OVERLAP: f64 = 0.6;
/// Deviation of the Asn–GlcNAc amide from planar, in degrees, above which it
/// is reported as twisted.
pub const TWISTED_AMIDE_DEGREES: f64 = 15.0;

pub(crate) const BACKBONE: [&str; 5] = ["N", "CA", "C", "O", "OXT"];
const RING: [&str; 6] = ["O5", "C1", "C2", "C3", "C4", "C5"];
/// A covalent bond between heavy atoms of two residues is shorter than this.
const LINK_DISTANCE: f64 = 1.9;
/// An atom of the input and an atom of the prepared system this close (Å)
/// before minimization are the same atom.
const SAME_ATOM_DISTANCE: f64 = 0.05;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RepairOptions {
    /// Protein residues with an atom this close to the anchor's CB are part
    /// of the minimized system (Å).
    pub crop_radius: f64,
    /// Side chains with a heavy atom this close to the glycan or to the
    /// anchor's amide are free to move (Å).
    pub neighbour_radius: f64,
    /// Tether of every free heavy atom to its starting position,
    /// `E = k d²` (kcal/mol/Å²).
    pub heavy_restraint: f64,
    /// Restraint of the CB–CG–ND2–C1 dihedral to trans,
    /// `E = k (|φ| − π)²` (kcal/mol/rad²).
    pub amide_restraint: f64,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    /// OBC2 implicit solvent. Without it the energy is in vacuum.
    pub obc2: bool,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            crop_radius: 16.0,
            neighbour_radius: 5.0,
            heavy_restraint: 8.0,
            amide_restraint: 25.0,
            max_iterations: 150,
            gradient_tolerance: 1.0e-2,
            obc2: true,
        }
    }
}

/// An N-glycan on its asparagine.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RepairSite {
    pub anchor: ResidueId,
    /// The glycan's residues, the one bonded to the asparagine first.
    pub glycan: Vec<ResidueId>,
}

/// Geometry of one site that a reader can judge.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SiteGeometry {
    /// Largest overlap (Å) of the first sugar or the anchor's amide with the
    /// rest of the protein; above [`SEVERE_CLASH_OVERLAP`] it is a severe clash.
    pub root_overlap: f64,
    /// The same for the whole glycan.
    pub glycan_overlap: f64,
    /// Degrees of the CB–CG–ND2–C1 dihedral from planar (trans).
    pub amide_deviation: f64,
    /// ND2–C1 distance (Å).
    pub link_bond: f64,
    /// CG–ND2–C1 angle (degrees).
    pub link_angle: f64,
    /// How far the glycan's worst pyranose ring is from a chair: its
    /// Cremer–Pople θ measured from the nearer pole (⁴C₁ at 0°, ¹C₄ at 180°,
    /// the chair of L-fucose), in degrees. 90 is a boat or a skew.
    pub worst_ring_theta: f64,
}

impl SiteGeometry {
    pub fn severe_clash(&self) -> bool {
        self.glycan_overlap > SEVERE_CLASH_OVERLAP
    }
    pub fn twisted_amide(&self) -> bool {
        self.amide_deviation > TWISTED_AMIDE_DEGREES
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum RepairOutcome {
    Repaired {
        before: SiteGeometry,
        after: SiteGeometry,
        /// RMS shift of the first sugar's heavy atoms (Å).
        root_shift: f64,
        /// RMS shift of all the glycan's heavy atoms (Å).
        glycan_shift: f64,
        /// Residues whose side chains were free to move, the anchor excluded.
        neighbours: Vec<ResidueId>,
        /// Glycan residues in the minimized system; fewer than the site has
        /// when the outermost ones could not be parameterized.
        glycan_residues: usize,
        iterations: usize,
        converged: bool,
    },
    /// The site is left as it was.
    Kept { reason: String },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RepairSiteReport {
    pub site: RepairSite,
    #[serde(flatten)]
    pub outcome: RepairOutcome,
}

#[derive(Debug, Clone)]
pub struct RepairResult {
    pub structure: Structure,
    pub sites: Vec<RepairSiteReport>,
}

/// Progress of [`repair`]: one event before each site.
#[derive(Debug, Clone)]
pub struct RepairProgress {
    pub index: usize,
    pub total: usize,
    pub anchor: ResidueId,
}

/// The N-glycans of a structure: every asparagine whose ND2 is bonded to the
/// C1 of a sugar, with the sugars reached from it.
pub fn find_sites(structure: &Structure) -> Vec<RepairSite> {
    let residues = structure.residues();
    let names = residues
        .iter()
        .map(|residue| (residue.id.clone(), residue.name.clone()))
        .collect::<BTreeMap<_, _>>();
    let heavy = heavy_atoms(structure);
    let sugars = residues
        .iter()
        .filter(|residue| is_sugar(&residue.name))
        .map(|residue| residue.id.clone())
        .collect::<Vec<_>>();
    let mut sites = Vec::new();
    for residue in &residues {
        if !matches!(residue.name.as_str(), "ASN" | "NLN") {
            continue;
        }
        let Some(nd2) = atom_position(structure, &residue.id, "ND2") else {
            continue;
        };
        let root = sugars.iter().find(|sugar| {
            atom_position(structure, sugar, "C1")
                .is_some_and(|c1| distance(nd2, c1) < LINK_DISTANCE)
        });
        let Some(root) = root else { continue };
        // Walk the glycan over inter-residue bonds, breadth first, so that
        // dropping residues from the end removes the outermost first.
        let mut glycan = vec![root.clone()];
        let mut next = 0;
        while next < glycan.len() {
            let current = glycan[next].clone();
            next += 1;
            for sugar in &sugars {
                if glycan.contains(sugar) {
                    continue;
                }
                let bonded = heavy.get(&current).into_iter().flatten().any(|(_, first)| {
                    heavy
                        .get(sugar)
                        .into_iter()
                        .flatten()
                        .any(|(_, second)| distance(*first, *second) < LINK_DISTANCE)
                });
                if bonded {
                    glycan.push(sugar.clone());
                }
            }
        }
        debug_assert!(glycan.iter().all(|id| names.contains_key(id)));
        sites.push(RepairSite {
            anchor: residue.id.clone(),
            glycan,
        });
    }
    sites
}

/// Repair every N-glycan of `structure` in turn; later sites see the
/// coordinates the earlier ones were left with. A site that cannot be
/// repaired is left as it was and says why.
pub fn repair<F>(
    structure: &Structure,
    options: &RepairOptions,
    mut progress: F,
) -> Result<RepairResult, RelaxError>
where
    F: FnMut(RepairProgress),
{
    let sites = find_sites(structure);
    let mut current = structure.clone();
    let mut reports = Vec::with_capacity(sites.len());
    for (index, site) in sites.iter().enumerate() {
        progress(RepairProgress {
            index,
            total: sites.len(),
            anchor: site.anchor.clone(),
        });
        let outcome = match repair_site(&current, site, options) {
            Ok((next, outcome)) => {
                current = next;
                outcome
            }
            Err(error) => RepairOutcome::Kept {
                reason: error.to_string(),
            },
        };
        reports.push(RepairSiteReport {
            site: site.clone(),
            outcome,
        });
    }
    Ok(RepairResult {
        structure: current,
        sites: reports,
    })
}

/// Geometry of one site as it stands in `structure`.
pub fn site_geometry(structure: &Structure, site: &RepairSite) -> Option<SiteGeometry> {
    let position = |residue: &ResidueId, name: &str| atom_position(structure, residue, name);
    let root = site.glycan.first()?;
    let cb = position(&site.anchor, "CB")?;
    let cg = position(&site.anchor, "CG")?;
    let nd2 = position(&site.anchor, "ND2")?;
    let od1 = position(&site.anchor, "OD1")?;
    let c1 = position(root, "C1")?;
    let heavy = heavy_atoms(structure);
    let names = structure
        .residues()
        .into_iter()
        .map(|residue| (residue.id, residue.name))
        .collect::<BTreeMap<_, _>>();
    // The rest of the protein: every heavy atom of an amino acid other than the anchor.
    let others = heavy
        .iter()
        .filter(|(id, _)| **id != site.anchor && names.get(*id).is_some_and(|name| !is_sugar(name)))
        .flat_map(|(_, atoms)| atoms.iter())
        .filter_map(|(name, at)| vdw_radius(name).map(|radius| (*at, radius)))
        .collect::<Vec<_>>();
    let overlap = |atoms: &[(Vec3, f64)]| {
        atoms
            .iter()
            .flat_map(|(at, radius)| {
                others
                    .iter()
                    .map(move |(other, other_radius)| radius + other_radius - distance(*at, *other))
            })
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let amide = [(cg, 1.70), (nd2, 1.55), (od1, 1.52)];
    let sugar_atoms = |residue: &ResidueId| {
        heavy
            .get(residue)
            .into_iter()
            .flatten()
            .filter_map(|(name, at)| vdw_radius(name).map(|radius| (*at, radius)))
            .collect::<Vec<_>>()
    };
    let mut root_atoms = amide.to_vec();
    root_atoms.extend(sugar_atoms(root));
    let mut glycan_atoms = amide.to_vec();
    for residue in &site.glycan {
        glycan_atoms.extend(sugar_atoms(residue));
    }
    let worst_ring_theta = site
        .glycan
        .iter()
        .filter_map(|residue| {
            let ring = RING
                .iter()
                .map(|name| position(residue, name))
                .collect::<Option<Vec<_>>>()?;
            let theta = cremer_pople_theta(&ring);
            Some(theta.min(180.0 - theta))
        })
        .fold(0.0, f64::max);
    Some(SiteGeometry {
        root_overlap: overlap(&root_atoms),
        glycan_overlap: overlap(&glycan_atoms),
        amide_deviation: 180.0 - dihedral(cb, cg, nd2, c1).to_degrees().abs(),
        link_bond: distance(nd2, c1),
        link_angle: angle(cg, nd2, c1).to_degrees(),
        worst_ring_theta,
    })
}

/// The amino acids a glycan overlaps by more than [`SEVERE_CLASH_OVERLAP`],
/// each with its deepest overlap (Å), deepest first. This is the one clash
/// rule of the engine's readouts: the builder's report and Repack's use it alike.
pub fn severe_partners(structure: &Structure, site: &RepairSite) -> Vec<(ResidueId, f64)> {
    let heavy = heavy_atoms(structure);
    let names = structure
        .residues()
        .into_iter()
        .map(|residue| (residue.id, residue.name))
        .collect::<BTreeMap<_, _>>();
    let mut mine = ["CG", "ND2", "OD1"]
        .iter()
        .filter_map(|name| {
            Some((
                atom_position(structure, &site.anchor, name)?,
                vdw_radius(name)?,
            ))
        })
        .collect::<Vec<_>>();
    for residue in &site.glycan {
        mine.extend(
            heavy
                .get(residue)
                .into_iter()
                .flatten()
                .filter_map(|(name, at)| vdw_radius(name).map(|radius| (*at, radius))),
        );
    }
    let mut partners = heavy
        .iter()
        .filter(|(id, _)| **id != site.anchor && names.get(*id).is_some_and(|name| !is_sugar(name)))
        .filter_map(|(id, atoms)| {
            let deepest = atoms
                .iter()
                .filter_map(|(name, at)| vdw_radius(name).map(|radius| (*at, radius)))
                .flat_map(|(at, radius)| {
                    mine.iter().map(move |(other, other_radius)| {
                        radius + other_radius - distance(at, *other)
                    })
                })
                .fold(f64::NEG_INFINITY, f64::max);
            (deepest > SEVERE_CLASH_OVERLAP).then(|| (id.clone(), deepest))
        })
        .collect::<Vec<_>>();
    partners.sort_by(|a, b| b.1.total_cmp(&a.1));
    partners
}

/// Repair one site. Returns the structure with the site's free atoms moved.
pub fn repair_site(
    structure: &Structure,
    site: &RepairSite,
    options: &RepairOptions,
) -> Result<(Structure, RepairOutcome), RelaxError> {
    let Some(before) = site_geometry(structure, site) else {
        return Ok((
            structure.clone(),
            RepairOutcome::Kept {
                reason: "the asparagine side chain or the first sugar is incomplete".into(),
            },
        ));
    };
    let kept = crop(structure, &site.anchor, options.crop_radius);
    // The whole glycan first; if GlySys cannot parameterize it (an unusual
    // outer residue), drop residues from the outside in, down to the first sugar.
    let mut error = None;
    for glycan_residues in (1..=site.glycan.len()).rev() {
        let glycan = &site.glycan[..glycan_residues];
        match minimize_site(structure, site, glycan, &kept, options) {
            Ok(minimized) => {
                let mut repaired = structure.clone();
                repaired.set_atom_positions(minimized.moved.iter().copied())?;
                let after = site_geometry(&repaired, site).unwrap_or(before);
                let shift = |residues: &[ResidueId]| {
                    let (sum, count) = heavy_ids(structure, residues)
                        .into_iter()
                        .filter_map(|id| {
                            Some(distance(
                                structure.atom_position(id)?,
                                repaired.atom_position(id)?,
                            ))
                        })
                        .fold((0.0, 0usize), |(sum, count), d| (sum + d * d, count + 1));
                    if count == 0 {
                        0.0
                    } else {
                        (sum / count as f64).sqrt()
                    }
                };
                return Ok((
                    repaired.clone(),
                    RepairOutcome::Repaired {
                        before,
                        after,
                        root_shift: shift(&site.glycan[..1]),
                        glycan_shift: shift(&site.glycan),
                        neighbours: minimized.neighbours,
                        glycan_residues,
                        iterations: minimized.iterations,
                        converged: minimized.converged,
                    },
                ));
            }
            Err(failure) => error = Some(failure),
        }
    }
    Ok((
        structure.clone(),
        RepairOutcome::Kept {
            reason: error.map_or_else(|| "the glycan is empty".into(), |error| error.to_string()),
        },
    ))
}

struct Minimized {
    /// New positions of atoms of the input structure.
    moved: Vec<(AtomId, Vec3)>,
    neighbours: Vec<ResidueId>,
    iterations: usize,
    converged: bool,
}

fn minimize_site(
    structure: &Structure,
    site: &RepairSite,
    glycan: &[ResidueId],
    kept: &BTreeSet<ResidueId>,
    options: &RepairOptions,
) -> Result<Minimized, RelaxError> {
    let glycan_set = glycan.iter().cloned().collect::<BTreeSet<_>>();
    let removed = structure
        .residues()
        .into_iter()
        .map(|residue| residue.id)
        .filter(|id| !kept.contains(id) && !glycan_set.contains(id))
        .collect::<BTreeSet<_>>();
    let mut cropped = structure.clone();
    cropped.remove_residues(&removed);
    let build = BuildOptions {
        repair: true,
        // An anchor without neighbours in its chain (a glycopeptide of one
        // residue) is parameterized as it stands.
        lone_residues: true,
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let system = SystemBuilder::new(build)?.prepare_pdb_str(&cropped.to_pdb_string())?;

    let residue_of = residue_of_atoms(&system);
    let index = |residue: &ResidueId, name: &str| {
        system.residues().iter().find_map(|candidate| {
            (candidate.chain() == residue.chain
                && candidate.number() == residue.number
                && candidate.insertion_code() == residue.insertion_code)
                .then(|| {
                    candidate
                        .atom_range()
                        .find(|atom| system.atoms()[*atom].name() == name)
                })
                .flatten()
        })
    };
    let missing = |what: &str| RelaxError::Repair(format!("{what} is missing after preparation"));
    let cb = index(&site.anchor, "CB").ok_or_else(|| missing("the anchor's CB"))?;
    let cg = index(&site.anchor, "CG").ok_or_else(|| missing("the anchor's CG"))?;
    let nd2 = index(&site.anchor, "ND2").ok_or_else(|| missing("the anchor's ND2"))?;
    let od1 = index(&site.anchor, "OD1").ok_or_else(|| missing("the anchor's OD1"))?;
    let c1 = index(&glycan[0], "C1").ok_or_else(|| missing("the first sugar's C1"))?;
    if !system.bonds().iter().any(
        |bond| matches!(bond.atoms(), [a, b] if (a == nd2 && b == c1) || (a == c1 && b == nd2)),
    ) {
        return Err(RelaxError::Repair(
            "the asparagine and the first sugar are not bonded after preparation".into(),
        ));
    }

    let start = system.coordinates();
    let atoms = system.atoms();
    let is_hydrogen = |atom: usize| atoms[atom].element() == 1;
    let in_glycan = |atom: usize| glycan_set.contains(&residue_of[atom]);
    let glycan_heavy = (0..atoms.len())
        .filter(|atom| in_glycan(*atom) && !is_hydrogen(*atom))
        .collect::<Vec<_>>();
    let near_squared = options.neighbour_radius.powi(2);
    let mut neighbours = BTreeSet::new();
    for atom in 0..atoms.len() {
        if is_hydrogen(atom) || in_glycan(atom) || residue_of[atom] == site.anchor {
            continue;
        }
        let close = glycan_heavy
            .iter()
            .chain([cg, nd2, od1].iter())
            .any(|other| squared_distance(start[atom], start[*other]) < near_squared);
        if close {
            neighbours.insert(residue_of[atom].clone());
        }
    }
    // Free: the glycan, and the side chains of the anchor and of its
    // neighbours. Hydrogens follow the heavy atom they are bonded to, so the
    // backbone and everything further away stay where they are.
    let mut free = vec![false; atoms.len()];
    for atom in 0..atoms.len() {
        if is_hydrogen(atom) {
            continue;
        }
        free[atom] = in_glycan(atom)
            || ((residue_of[atom] == site.anchor || neighbours.contains(&residue_of[atom]))
                && !BACKBONE.contains(&atoms[atom].name()));
    }
    for bond in system.bonds() {
        let [a, b] = bond.atoms();
        if is_hydrogen(a) && !is_hydrogen(b) {
            free[a] = free[b];
        } else if is_hydrogen(b) && !is_hydrogen(a) {
            free[b] = free[a];
        }
    }
    let movable = (0..atoms.len())
        .filter(|atom| free[*atom])
        .collect::<Vec<_>>();
    if movable.is_empty() {
        return Err(RelaxError::EmptySelection);
    }
    let tethered = movable
        .iter()
        .copied()
        .filter(|atom| !is_hydrogen(*atom))
        .collect::<Vec<_>>();

    let energy_options = EnergyOptions {
        obc2: options.obc2.then(Obc2Options::default),
        ..EnergyOptions::default()
    };
    let evaluator = EnergyEvaluator::new(&system, energy_options)?.with_selection(
        AtomSelection::from_indices(atoms.len(), movable.iter().copied()),
    )?;
    let mut objective = RepairObjective {
        evaluator,
        start: &start,
        slot: {
            let mut slot = vec![usize::MAX; atoms.len()];
            for (offset, atom) in movable.iter().enumerate() {
                slot[*atom] = offset;
            }
            slot
        },
        movable: &movable,
        tethered: &tethered,
        heavy_restraint: options.heavy_restraint,
        amide: (options.amide_restraint > 0.0)
            .then_some(([cb, cg, nd2, c1], options.amide_restraint)),
    };
    let initial = movable
        .iter()
        .flat_map(|atom| [start[*atom].x, start[*atom].y, start[*atom].z])
        .collect::<Vec<_>>();
    let lbfgs = LbfgsConfig {
        max_iterations: options.max_iterations,
        gradient_tolerance: options.gradient_tolerance,
        // The first step out of a clashing start must not throw atoms.
        max_coordinate_step: Some(0.2),
        ..LbfgsConfig::default()
    };
    let outcome = lbfgs_minimize_with_progress(&mut objective, &initial, &lbfgs, |_| {})?;
    let finished = objective.coordinates(&outcome.point);

    // Back to the input structure. Preparation renames atoms (a GlcNAc's C7
    // becomes GLYCAM's C2N) but does not move the ones it was given, so each
    // atom of a moved residue is found by where it started. A hydrogen the
    // preparation rebuilt elsewhere follows the heavy atom nearest to it.
    let moved_residues = movable
        .iter()
        .map(|atom| residue_of[*atom].clone())
        .collect::<BTreeSet<_>>();
    let mut system_atoms: BTreeMap<&ResidueId, Vec<usize>> = BTreeMap::new();
    for (atom, residue) in residue_of.iter().enumerate() {
        system_atoms.entry(residue).or_default().push(atom);
    }
    let mut moved = Vec::new();
    let mut followers = Vec::new();
    for atom in structure.iter_atoms() {
        if !moved_residues.contains(&atom.residue) {
            continue;
        }
        let hydrogen = is_hydrogen_atom(atom.element, atom.name);
        let counterpart = system_atoms
            .get(&atom.residue)
            .into_iter()
            .flatten()
            .filter(|candidate| is_hydrogen(**candidate) == hydrogen)
            .map(|candidate| {
                (
                    *candidate,
                    squared_distance(start[*candidate], atom.position),
                )
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, d2)| *d2 < SAME_ATOM_DISTANCE * SAME_ATOM_DISTANCE);
        match counterpart {
            Some((index, _)) => {
                if free[index] {
                    moved.push((atom.id, finished[index]));
                }
            }
            None if hydrogen => followers.push((atom.id, atom.residue.clone(), atom.position)),
            None => {
                // A heavy atom that the prepared system does not have would
                // be left behind while its residue moves.
                return Err(RelaxError::Repair(format!(
                    "{} {} has no counterpart in the prepared system",
                    atom.residue, atom.name
                )));
            }
        }
    }
    for (id, residue, position) in followers {
        let nearest = system_atoms
            .get(&residue)
            .into_iter()
            .flatten()
            .filter(|candidate| !is_hydrogen(**candidate))
            .map(|candidate| (*candidate, squared_distance(start[*candidate], position)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((heavy, _)) = nearest {
            let shift = sub(finished[heavy], start[heavy]);
            moved.push((
                id,
                Vec3 {
                    x: position.x + shift.x,
                    y: position.y + shift.y,
                    z: position.z + shift.z,
                },
            ));
        }
    }
    Ok(Minimized {
        moved,
        neighbours: neighbours.into_iter().collect(),
        iterations: outcome.iterations,
        converged: outcome.converged,
    })
}

pub(crate) struct RepairObjective<'a> {
    pub(crate) evaluator: EnergyEvaluator<'a>,
    pub(crate) start: &'a [Vec3],
    /// Offset of each atom among the movable ones, `usize::MAX` if fixed.
    pub(crate) slot: Vec<usize>,
    pub(crate) movable: &'a [usize],
    pub(crate) tethered: &'a [usize],
    pub(crate) heavy_restraint: f64,
    pub(crate) amide: Option<([usize; 4], f64)>,
}

impl RepairObjective<'_> {
    pub(crate) fn coordinates(&self, point: &[f64]) -> Vec<Vec3> {
        let mut coordinates = self.start.to_vec();
        for (offset, atom) in self.movable.iter().enumerate() {
            coordinates[*atom] = Vec3 {
                x: point[offset * 3],
                y: point[offset * 3 + 1],
                z: point[offset * 3 + 2],
            };
        }
        coordinates
    }
}

impl DifferentiableObjective for RepairObjective<'_> {
    fn dimension(&self) -> usize {
        self.movable.len() * 3
    }

    fn value_gradient(&mut self, point: &[f64], gradient: &mut [f64]) -> glysys_opt::Result<f64> {
        let coordinates = self.coordinates(point);
        let result = self
            .evaluator
            .energy_and_gradient(&coordinates)
            .map_err(|_| glysys_opt::OptimizationError::NonFiniteObjective)?;
        let mut total = result.total();
        let derivatives = result
            .gradients
            .as_ref()
            .ok_or(glysys_opt::OptimizationError::NonFiniteObjective)?;
        for (offset, atom) in self.movable.iter().enumerate() {
            gradient[offset * 3] = derivatives[*atom].x;
            gradient[offset * 3 + 1] = derivatives[*atom].y;
            gradient[offset * 3 + 2] = derivatives[*atom].z;
        }
        if self.heavy_restraint > 0.0 {
            for atom in self.tethered {
                let offset = self.slot[*atom] * 3;
                let delta = sub(coordinates[*atom], self.start[*atom]);
                total += self.heavy_restraint * dot(delta, delta);
                gradient[offset] += 2.0 * self.heavy_restraint * delta.x;
                gradient[offset + 1] += 2.0 * self.heavy_restraint * delta.y;
                gradient[offset + 2] += 2.0 * self.heavy_restraint * delta.z;
            }
        }
        if let Some((atoms, k)) = self.amide {
            let points = atoms.map(|atom| coordinates[atom]);
            let phi = dihedral(points[0], points[1], points[2], points[3]);
            let off = phi.abs() - std::f64::consts::PI;
            total += k * off * off;
            let scale = 2.0 * k * off * phi.signum();
            // Central differences of the dihedral: twelve cheap evaluations.
            const STEP: f64 = 1.0e-5;
            for (which, atom) in atoms.iter().enumerate() {
                let offset = self.slot[*atom];
                if offset == usize::MAX {
                    continue;
                }
                for axis in 0..3 {
                    let shifted = |sign: f64| {
                        let mut moved = points;
                        match axis {
                            0 => moved[which].x += sign * STEP,
                            1 => moved[which].y += sign * STEP,
                            _ => moved[which].z += sign * STEP,
                        }
                        dihedral(moved[0], moved[1], moved[2], moved[3])
                    };
                    let mut difference = shifted(1.0) - shifted(-1.0);
                    // The dihedral wraps at ±π, where the restraint has its minimum.
                    difference = (difference + std::f64::consts::PI)
                        .rem_euclid(2.0 * std::f64::consts::PI)
                        - std::f64::consts::PI;
                    gradient[offset * 3 + axis] += scale * difference / (2.0 * STEP);
                }
            }
        }
        Ok(total)
    }
}

/// Protein residues within `radius` of the anchor's CB, in runs of at least
/// three along the chain (shorter runs are fragments of no use to the
/// anchor's surroundings); the anchor's own run is kept whatever its length.
fn crop(structure: &Structure, anchor: &ResidueId, radius: f64) -> BTreeSet<ResidueId> {
    let Some(cb) = atom_position(structure, anchor, "CB") else {
        return BTreeSet::from([anchor.clone()]);
    };
    let residues = structure.residues();
    let mut near = BTreeSet::new();
    for atom in structure.iter_atoms() {
        if distance(atom.position, cb) < radius {
            near.insert(atom.residue.clone());
        }
    }
    let mut kept = BTreeSet::new();
    let mut run: Vec<ResidueId> = Vec::new();
    let mut flush = |run: &mut Vec<ResidueId>| {
        if run.len() >= 3 || run.contains(anchor) {
            kept.extend(run.iter().cloned());
        }
        run.clear();
    };
    for residue in residues.iter().filter(|residue| !is_sugar(&residue.name)) {
        if !is_amino_acid(&residue.name) || !near.contains(&residue.id) {
            flush(&mut run);
            continue;
        }
        let continues = run.last().is_some_and(|last| {
            last.chain == residue.id.chain && (residue.id.number - last.number) <= 1
        });
        if !continues {
            flush(&mut run);
        }
        run.push(residue.id.clone());
    }
    flush(&mut run);
    kept
}

pub(crate) fn residue_of_atoms(system: &ParameterizedSystem) -> Vec<ResidueId> {
    let mut residue_of = vec![
        ResidueId {
            chain: String::new(),
            number: 0,
            insertion_code: None,
        };
        system.atom_count()
    ];
    for residue in system.residues() {
        let id = ResidueId {
            chain: residue.chain().into(),
            number: residue.number(),
            insertion_code: residue.insertion_code(),
        };
        for atom in residue.atom_range() {
            residue_of[atom] = id.clone();
        }
    }
    residue_of
}

fn heavy_atoms(structure: &Structure) -> BTreeMap<ResidueId, Vec<(String, Vec3)>> {
    let mut heavy: BTreeMap<ResidueId, Vec<(String, Vec3)>> = BTreeMap::new();
    for atom in structure.iter_atoms() {
        if !is_hydrogen_atom(atom.element, atom.name) {
            heavy
                .entry(atom.residue.clone())
                .or_default()
                .push((atom.name.to_string(), atom.position));
        }
    }
    heavy
}

fn heavy_ids(structure: &Structure, residues: &[ResidueId]) -> Vec<AtomId> {
    structure
        .iter_atoms()
        .filter(|atom| {
            residues.contains(&atom.residue) && !is_hydrogen_atom(atom.element, atom.name)
        })
        .map(|atom| atom.id)
        .collect()
}

fn atom_position(structure: &Structure, residue: &ResidueId, name: &str) -> Option<Vec3> {
    structure.atom_position(structure.find_atom(residue, name)?)
}

pub(crate) fn is_hydrogen_atom(element: &str, name: &str) -> bool {
    if element.trim().is_empty() {
        name.trim_start_matches(|c: char| c.is_ascii_digit())
            .starts_with('H')
    } else {
        element.trim().eq_ignore_ascii_case("H")
    }
}

pub(crate) fn is_amino_acid(name: &str) -> bool {
    !is_glycan_residue_name(name) && !matches!(name, "HOH" | "WAT" | "Na+" | "Cl-" | "ACE" | "NME")
}

/// A sugar: not an amino acid, a cap, water or an ion, and with a ring.
fn is_sugar(name: &str) -> bool {
    is_glycan_residue_name(name)
}

/// Bondi radii of the elements a glycoprotein's heavy atoms have, by the
/// first letter of the atom name.
pub(crate) fn vdw_radius(atom_name: &str) -> Option<f64> {
    match atom_name
        .trim_start_matches(|c: char| c.is_ascii_digit())
        .chars()
        .next()?
    {
        'C' => Some(1.70),
        'N' => Some(1.55),
        'O' => Some(1.52),
        'S' => Some(1.80),
        _ => None,
    }
}

pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    Vec3 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

pub(crate) fn dot(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

fn scale(a: Vec3, factor: f64) -> Vec3 {
    Vec3 {
        x: a.x * factor,
        y: a.y * factor,
        z: a.z * factor,
    }
}

pub(crate) fn squared_distance(a: Vec3, b: Vec3) -> f64 {
    let delta = sub(a, b);
    dot(delta, delta)
}

pub(crate) fn distance(a: Vec3, b: Vec3) -> f64 {
    squared_distance(a, b).sqrt()
}

/// Angle at `b`, in radians.
pub(crate) fn angle(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let (u, v) = (sub(a, b), sub(c, b));
    (dot(u, v) / (dot(u, u).sqrt() * dot(v, v).sqrt()))
        .clamp(-1.0, 1.0)
        .acos()
}

/// Dihedral a–b–c–d in radians, in (−π, π]; trans is ±π.
pub(crate) fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f64 {
    let b0 = sub(a, b);
    let axis = sub(c, b);
    let b2 = sub(d, c);
    let axis = scale(axis, 1.0 / dot(axis, axis).sqrt());
    let v = sub(b0, scale(axis, dot(b0, axis)));
    let w = sub(b2, scale(axis, dot(b2, axis)));
    dot(cross(axis, v), w).atan2(dot(v, w))
}

/// Cremer–Pople θ in degrees of a six-membered ring given in ring order
/// (O5, C1, C2, C3, C4, C5): 0 is the ⁴C₁ chair of a D-pyranose.
pub(crate) fn cremer_pople_theta(ring: &[Vec3]) -> f64 {
    let n = ring.len() as f64;
    let centre = scale(
        ring.iter().fold(
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            |sum, at| Vec3 {
                x: sum.x + at.x,
                y: sum.y + at.y,
                z: sum.z + at.z,
            },
        ),
        1.0 / n,
    );
    let centred = ring.iter().map(|at| sub(*at, centre)).collect::<Vec<_>>();
    let weighted = |f: fn(f64) -> f64| {
        centred.iter().enumerate().fold(
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            |sum, (j, at)| {
                let w = f(2.0 * std::f64::consts::PI * j as f64 / n);
                Vec3 {
                    x: sum.x + at.x * w,
                    y: sum.y + at.y * w,
                    z: sum.z + at.z * w,
                }
            },
        )
    };
    let normal = cross(weighted(f64::sin), weighted(f64::cos));
    let normal = scale(normal, 1.0 / dot(normal, normal).sqrt());
    let z = centred
        .iter()
        .map(|at| dot(*at, normal))
        .collect::<Vec<_>>();
    let phase = |j: usize| 2.0 * std::f64::consts::PI * 2.0 * j as f64 / n;
    let q2c = (1.0f64 / 3.0).sqrt()
        * z.iter()
            .enumerate()
            .map(|(j, z)| z * phase(j).cos())
            .sum::<f64>();
    let q2s = -(1.0f64 / 3.0).sqrt()
        * z.iter()
            .enumerate()
            .map(|(j, z)| z * phase(j).sin())
            .sum::<f64>();
    let q3 = (1.0f64 / 6.0).sqrt()
        * z.iter()
            .enumerate()
            .map(|(j, z)| if j % 2 == 0 { *z } else { -*z })
            .sum::<f64>();
    q2c.hypot(q2s).atan2(q3).to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f64, y: f64, z: f64) -> Vec3 {
        Vec3 { x, y, z }
    }

    #[test]
    fn dihedral_of_a_trans_and_a_cis_chain() {
        let trans = dihedral(
            at(1.0, 1.0, 0.0),
            at(1.0, 0.0, 0.0),
            at(0.0, 0.0, 0.0),
            at(0.0, -1.0, 0.0),
        );
        assert!((trans.abs() - std::f64::consts::PI).abs() < 1e-12);
        let cis = dihedral(
            at(1.0, 1.0, 0.0),
            at(1.0, 0.0, 0.0),
            at(0.0, 0.0, 0.0),
            at(0.0, 1.0, 0.0),
        );
        assert!(cis.abs() < 1e-12);
    }

    #[test]
    fn chair_and_inverted_chair_are_the_two_poles() {
        // An ideal chair: alternate atoms above and below a regular hexagon.
        let ring = |sign: f64| {
            (0..6)
                .map(|j| {
                    let a = std::f64::consts::PI / 3.0 * j as f64;
                    at(
                        1.4 * a.cos(),
                        1.4 * a.sin(),
                        sign * if j % 2 == 0 { 0.25 } else { -0.25 },
                    )
                })
                .collect::<Vec<_>>()
        };
        let one = cremer_pople_theta(&ring(1.0));
        let other = cremer_pople_theta(&ring(-1.0));
        assert!(one.min(other) < 1e-6, "{one} {other}");
        assert!((one.max(other) - 180.0).abs() < 1e-6, "{one} {other}");
    }

    #[test]
    fn the_amide_restraint_gradient_matches_its_energy() {
        // E = k (|φ| − π)² by finite differences of the same expression.
        let points = [
            at(0.3, 1.1, 0.2),
            at(1.0, 0.0, 0.0),
            at(0.0, 0.0, 0.1),
            at(-0.2, -1.0, 0.6),
        ];
        let energy = |points: [Vec3; 4]| {
            let off =
                dihedral(points[0], points[1], points[2], points[3]).abs() - std::f64::consts::PI;
            25.0 * off * off
        };
        let phi = dihedral(points[0], points[1], points[2], points[3]);
        let analytic_scale = 2.0 * 25.0 * (phi.abs() - std::f64::consts::PI) * phi.signum();
        let mut moved = points;
        moved[3].x += 1e-6;
        let mut back = points;
        back[3].x -= 1e-6;
        let numeric = (energy(moved) - energy(back)) / 2e-6;
        let dphi = (dihedral(moved[0], moved[1], moved[2], moved[3])
            - dihedral(back[0], back[1], back[2], back[3]))
            / 2e-6;
        assert!(
            (numeric - analytic_scale * dphi).abs() < 1e-5,
            "{numeric} {}",
            analytic_scale * dphi
        );
    }
}
