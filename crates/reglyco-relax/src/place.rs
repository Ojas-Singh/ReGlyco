//! Placement of the first sugar of an N-glycan on an empty asparagine.
//!
//! This is "Mode A" of GlycoRepack. For one site:
//!
//! 1. LigandMPNN's side-chain packer packs the protein around the site
//!    without any sugar and is asked where it would put the asparagine's own
//!    side chain (`reglyco-packer`).
//! 2. 720 poses of the glycosylated asparagine are scored against the pocket
//!    and a diverse short list of twelve is kept (`reglyco-repack`).
//! 3. For each of the first five, the packer repacks the neighbours with the
//!    sugar present, and the candidate is minimized with them in OBC2
//!    (ff14SB + GLYCAM06j), backbone fixed, the amide restrained to planar.
//! 4. One candidate is chosen from the relaxed energies and three of the
//!    Stage-1 terms, by fixed weights.
//!
//! The result is the asparagine's side chain, the first GlcNAc and the side
//! chains that were relaxed with them; attaching the rest of the glycan is
//! the builder's part.

use std::collections::{BTreeMap, BTreeSet};

use glysys::{BuildOptions, ResidueId, Structure, SystemBuilder, Vec3};
use glysys_energy::{AtomSelection, EnergyEvaluator, EnergyOptions, Obc2Options};
use glysys_opt::{LbfgsConfig, lbfgs_minimize_with_progress};
use reglyco_packer::model::Input as PackerInput;
use reglyco_packer::{Packed, Packer, atom14_names, residue_type};
use reglyco_repack::features::Terms;
use reglyco_repack::geometry::V3;
use reglyco_repack::glyco::ROOT;
use reglyco_repack::packer::{PackerAnchor, PackerProbe};
use reglyco_repack::pocket::{Pocket, SourceResidue};
use reglyco_repack::score::{Rerank, Scorer};

use crate::RelaxError;
use crate::repair::{
    BACKBONE, RepairObjective, cremer_pople_theta, dihedral, distance, is_amino_acid,
    is_hydrogen_atom, residue_of_atoms, vdw_radius,
};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PlaceOptions {
    /// Residues with an atom this close to the anchor's CB are given to the packer (Å).
    pub packer_radius: f64,
    /// Residues with an atom this close to the anchor's CB are in the minimized system (Å).
    pub crop_radius: f64,
    /// Side chains this close to any candidate's amide or sugar are repacked
    /// with the sugar and free in the minimization (Å).
    pub neighbour_radius: f64,
    /// Restraint of the CB–CG–ND2–C1 dihedral to trans (kcal/mol/rad²).
    pub amide_restraint: f64,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    /// Score the candidates against the pocket as the packer packs it
    /// without a sugar (every side chain within `packer_radius` rebuilt), and
    /// minimize them in it: the protocol that was benchmarked, and the
    /// default. Without it the structure's own side chains are the pocket,
    /// and only the sugar's neighbours are repacked.
    pub repack_pocket: bool,
}

impl Default for PlaceOptions {
    fn default() -> Self {
        Self {
            packer_radius: 25.0,
            crop_radius: 16.0,
            neighbour_radius: 5.5,
            amide_restraint: 25.0,
            max_iterations: 150,
            gradient_tolerance: 1.0e-2,
            repack_pocket: true,
        }
    }
}

/// One relaxed candidate.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PlacedCandidate {
    /// Index in the 720-pose grid.
    pub index: usize,
    pub stage1_score: f64,
    /// OBC2 energy after relaxation (kcal/mol); `None` if it could not be relaxed.
    pub energy: Option<f64>,
    /// Value in the final choice; the largest wins.
    pub value: f64,
    /// RMSD of its relaxed first sugar to the chosen one's (Å).
    pub rmsd_to_chosen: Option<f64>,
    /// The three terms the choice weighs beside the energy: the packer's χ1
    /// density plus its χ2 density, the same with the amide flipped, and the
    /// backbone prior.
    #[serde(default)]
    pub terms: [f64; 3],
    /// The relaxed first sugar (the fourteen heavy atoms, as in
    /// [`Placement::root`]); `None` if it could not be relaxed.
    #[serde(default)]
    pub root: Option<[[f64; 3]; 14]>,
}

/// Where the first sugar goes.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    pub anchor: ResidueId,
    /// χ1, χ2 (to ND2) and the glycosidic φ (CG–ND2–C1–O5) of the chosen pose, degrees.
    pub chi1: f64,
    pub chi2: f64,
    pub phi: f64,
    /// CG, ND2, OD1.
    pub side: [[f64; 3]; 3],
    /// The GlcNAc's heavy atoms: C1 C2 C3 C4 C5 C6 C7 C8 N2 O3 O4 O5 O6 O7.
    pub root: [[f64; 3]; 14],
    /// Heavy side-chain atoms of the neighbours, relaxed with the chosen pose.
    pub neighbours: Vec<(ResidueId, String, [f64; 3])>,
    /// The relaxed candidates, in Stage-1 order; `chosen` indexes them.
    pub candidates: Vec<PlacedCandidate>,
    pub chosen: usize,
    /// How many relaxed candidates end within 1 Å of the chosen first sugar (itself included).
    pub agreement: usize,
    /// Deepest van der Waals overlap of the chosen amide and sugar with the rest of the protein (Å).
    pub overlap: f64,
    /// Degrees of the amide from planar, and of the ring from the ⁴C₁ chair.
    pub amide_deviation: f64,
    pub ring_theta: f64,
}

struct Residue {
    id: ResidueId,
    name: String,
    /// Heavy atoms.
    atoms: Vec<(String, Vec3)>,
}

impl Residue {
    fn atom(&self, name: &str) -> Option<Vec3> {
        self.atoms
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, at)| *at)
    }
}

fn v3(at: Vec3) -> V3 {
    [at.x, at.y, at.z]
}

fn vec3(at: V3) -> Vec3 {
    Vec3 {
        x: at[0],
        y: at[1],
        z: at[2],
    }
}

/// The standard name of a residue that a force field has renamed for its protonation or its link.
fn standard_name(name: &str) -> &str {
    match name {
        "HID" | "HIE" | "HIP" => "HIS",
        "CYX" | "CYM" => "CYS",
        "ASH" => "ASP",
        "GLH" => "GLU",
        "LYN" => "LYS",
        "NLN" => "ASN",
        other => other,
    }
}

fn amino_acids(structure: &Structure) -> Vec<Residue> {
    let mut atoms: BTreeMap<ResidueId, Vec<(String, Vec3)>> = BTreeMap::new();
    for atom in structure.iter_atoms() {
        if !is_hydrogen_atom(atom.element, atom.name) {
            atoms
                .entry(atom.residue.clone())
                .or_default()
                .push((atom.name.to_string(), atom.position));
        }
    }
    structure
        .residues()
        .into_iter()
        .filter(|residue| is_amino_acid(&residue.name))
        .filter_map(|residue| {
            let name = standard_name(&residue.name);
            if reglyco_repack::pocket::canonical_name(name) == "UNK" {
                return None;
            }
            let atoms = atoms.remove(&residue.id)?;
            Some(Residue {
                id: residue.id,
                name: name.to_string(),
                atoms,
            })
        })
        .collect()
}

/// Place the first sugar at `anchor`, an asparagine without a glycan.
pub fn place(
    structure: &Structure,
    anchor: &ResidueId,
    packer: &Packer,
    options: &PlaceOptions,
) -> Result<Placement, RelaxError> {
    let fail = |message: &str| RelaxError::Repair(message.to_string());
    let residues = amino_acids(structure);
    let anchor_at = residues
        .iter()
        .position(|residue| &residue.id == anchor)
        .ok_or_else(|| fail("the site is not an amino acid of the structure"))?;
    let cb = residues[anchor_at]
        .atom("CB")
        .ok_or_else(|| fail("the asparagine has no CB"))?;

    // 1. The packer's view: whole residues with an atom within its radius and a full backbone.
    let packed_set = residues
        .iter()
        .enumerate()
        .filter(|(_, residue)| {
            ["N", "CA", "C", "O"]
                .iter()
                .all(|name| residue.atom(name).is_some())
                && residue
                    .atoms
                    .iter()
                    .any(|(_, at)| distance(*at, cb) < options.packer_radius)
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let anchor_packed = packed_set
        .iter()
        .position(|index| *index == anchor_at)
        .ok_or_else(|| fail("the asparagine's backbone is incomplete"))?;
    let chains = packed_set
        .iter()
        .map(|index| residues[*index].id.chain.clone())
        .collect::<BTreeSet<_>>();
    let mut input = PackerInput {
        backbone: packed_set
            .iter()
            .map(|index| {
                ["N", "CA", "C", "O"].map(|name| {
                    residues[*index]
                        .atom(name)
                        .map(|at| [at.x as f32, at.y as f32, at.z as f32])
                        .expect("checked above")
                })
            })
            .collect(),
        sequence: packed_set
            .iter()
            // The anchor is an asparagine whatever the structure calls it (NLN in a GLYCAM file).
            .map(|index| {
                if *index == anchor_at {
                    residue_type("ASN")
                } else {
                    residue_type(reglyco_repack::pocket::canonical_name(
                        &residues[*index].name,
                    ))
                }
            })
            .collect(),
        residue_index: packed_set
            .iter()
            .map(|index| residues[*index].id.number as i64)
            .collect(),
        chain: packed_set
            .iter()
            .map(|index| {
                chains
                    .iter()
                    .position(|chain| chain == &residues[*index].id.chain)
                    .expect("a chain of the set") as i64
            })
            .collect(),
        ligand: Vec::new(),
    };
    let packed = packer.pack(&input);
    let wells = reglyco_repack::grid::wells();
    let probe = packer.probe(&input, &packed, anchor_packed, &wells);
    let anchor_probe = PackerAnchor {
        input_chi: [
            Some(packed.chi[anchor_packed][0] as f64),
            Some(packed.chi[anchor_packed][1] as f64),
        ],
        probe: Some(PackerProbe {
            chi1: probe.chi1,
            chi2: probe
                .chi2
                .try_into()
                .map_err(|_| fail("the packer did not answer for the three wells"))?,
        }),
    };

    // The protein the candidates are scored against and minimized in: the
    // structure's heavy atoms, with packed side chains where asked.
    let side_chain = |packed: &Packed, slot: usize| -> Vec<(String, Vec3)> {
        let names = atom14_names(input.sequence[slot]);
        // CB too: the packer builds it with the side chain.
        (4..14)
            .filter(|a| packed.present[slot][*a])
            .map(|a| {
                (
                    names[a].to_string(),
                    Vec3 {
                        x: packed.atoms[slot][a][0] as f64,
                        y: packed.atoms[slot][a][1] as f64,
                        z: packed.atoms[slot][a][2] as f64,
                    },
                )
            })
            .collect()
    };
    let mut protein = residues
        .iter()
        .map(|residue| residue.atoms.clone())
        .collect::<Vec<_>>();
    if options.repack_pocket {
        for (slot, index) in packed_set.iter().enumerate() {
            protein[*index].retain(|(name, _)| BACKBONE.contains(&name.as_str()));
            protein[*index].extend(side_chain(&packed, slot));
        }
    }

    // 2. Stage 1.
    let source = |index: usize| SourceResidue {
        name: residues[index].name.clone(),
        same_chain: residues[index].id.chain == anchor.chain,
        offset: residues[index].id.number - anchor.number,
        atoms: protein[index]
            .iter()
            .map(|(name, at)| (name.clone(), v3(*at)))
            .collect(),
    };
    let others = (0..residues.len())
        .filter(|index| *index != anchor_at)
        .map(source)
        .collect::<Vec<_>>();
    let mut anchor_source = source(anchor_at);
    anchor_source.name = "ASN".into();
    let pocket = Pocket::build(&anchor_source, &others)
        .ok_or_else(|| fail("the asparagine's backbone is incomplete"))?;
    let shortlist = reglyco_repack::stage1(&pocket, &anchor_probe)
        .ok_or_else(|| fail("the asparagine's backbone is incomplete"))?;
    let rerank = Rerank::frozen();
    let used = Scorer::frozen().relaxed().min(shortlist.len());

    // 3. One neighbour set for the site: side chains near any candidate of the short list.
    let mut near = BTreeSet::new();
    for (index, atoms) in protein.iter().enumerate() {
        if index == anchor_at {
            continue;
        }
        let close = atoms
            .iter()
            .filter(|(name, _)| !BACKBONE.contains(&name.as_str()))
            .any(|(_, at)| {
                shortlist.iter().any(|candidate| {
                    candidate
                        .pose
                        .side
                        .iter()
                        .chain(candidate.pose.root.iter())
                        .any(|mine| distance(*at, vec3(*mine)) < options.neighbour_radius)
                })
            });
        if close {
            near.insert(index);
        }
    }
    let kept = crop(&residues, &protein, anchor_at, cb, options.crop_radius);
    let slot_of = packed_set
        .iter()
        .enumerate()
        .map(|(slot, index)| (*index, slot))
        .collect::<BTreeMap<_, _>>();

    let mut relaxed: Vec<Option<Relaxed>> = Vec::with_capacity(used);
    let mut last_error = String::new();
    for candidate in shortlist.iter().take(used) {
        // The neighbours as the packer packs them with this candidate's sugar in place.
        input.ligand = candidate
            .pose
            .root
            .iter()
            .zip(ROOT)
            .map(|(at, name)| {
                (
                    [at[0] as f32, at[1] as f32, at[2] as f32],
                    match name.as_bytes()[0] {
                        b'N' => 7,
                        b'O' => 8,
                        _ => 6,
                    },
                )
            })
            .collect();
        let with_sugar = packer.pack(&input);
        let mut atoms = protein.clone();
        for index in near.iter().filter(|index| slot_of.contains_key(index)) {
            atoms[*index].retain(|(name, _)| BACKBONE.contains(&name.as_str()));
            atoms[*index].extend(side_chain(&with_sugar, slot_of[index]));
        }
        restore_overlapping(&mut atoms, &residues, &kept, anchor_at);
        // Pushed out of the protein near-rigidly; if that cannot be read as a glycan, as a rigid body.
        let attempt = |rigid: bool| {
            relax_candidate(
                &residues,
                &atoms,
                anchor_at,
                &kept,
                &near,
                &candidate.pose.side,
                &candidate.pose.root,
                options,
                rigid,
            )
        };
        match attempt(false).or_else(|_| attempt(true)) {
            Ok(result) => relaxed.push(Some(result)),
            Err(error) => {
                last_error = error.to_string();
                relaxed.push(None);
            }
        }
    }

    // 4. The choice.
    let energies = relaxed
        .iter()
        .map(|result| result.as_ref().map(|r| r.energy))
        .collect::<Vec<_>>();
    let terms = shortlist
        .iter()
        .take(used)
        .map(|candidate| candidate.terms)
        .collect::<Vec<Terms>>();
    let values = rerank.values(&energies, &terms);
    // The best value among the candidates that could be relaxed: a pose
    // GlySys cannot read as a glycan is not one to build on.
    let chosen = (0..used)
        .filter(|k| relaxed[*k].is_some())
        .max_by(|a, b| values[*a].total_cmp(&values[*b]).then(b.cmp(a)))
        .ok_or_else(|| {
            fail(&format!(
                "no candidate pose could be relaxed ({last_error})"
            ))
        })?;
    let Some(best) = &relaxed[chosen] else {
        return Err(fail("no candidate pose could be relaxed"));
    };
    let root_rmsd = |other: &Relaxed| {
        (best
            .root
            .iter()
            .zip(&other.root)
            .map(|(a, b)| distance(*a, *b).powi(2))
            .sum::<f64>()
            / 14.0)
            .sqrt()
    };
    let candidates = (0..used)
        .map(|k| PlacedCandidate {
            index: shortlist[k].index,
            stage1_score: shortlist[k].score,
            energy: energies[k],
            value: values[k],
            rmsd_to_chosen: relaxed[k].as_ref().map(root_rmsd),
            terms: [
                terms[k][0] + terms[k][1],
                terms[k][0] + terms[k][2],
                terms[k][3],
            ],
            root: relaxed[k].as_ref().map(|result| result.root.map(v3)),
        })
        .collect::<Vec<_>>();
    let agreement = candidates
        .iter()
        .filter(|candidate| candidate.rmsd_to_chosen.is_some_and(|rmsd| rmsd < 1.0))
        .count();
    let (n, ca) = (
        residues[anchor_at]
            .atom("N")
            .ok_or_else(|| fail("the asparagine has no N"))?,
        residues[anchor_at]
            .atom("CA")
            .ok_or_else(|| fail("the asparagine has no CA"))?,
    );
    let [cg, nd2, _] = best.side;
    let c1 = best.root[0];
    let o5 = best.root[ROOT.iter().position(|name| *name == "O5").expect("O5")];
    // The clash readout: amide and sugar against every other heavy atom of the protein as it now stands.
    let mine = best
        .side
        .iter()
        .zip(["CG", "ND2", "OD1"])
        .chain(best.root.iter().zip(ROOT));
    let moved = best
        .neighbours
        .iter()
        .map(|(index, name, at)| ((*index, name.as_str()), *at))
        .collect::<BTreeMap<_, _>>();
    let mut overlap = f64::NEG_INFINITY;
    for (at, name) in mine {
        let radius = vdw_radius(name).unwrap_or(1.7);
        for (index, atoms) in protein
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != anchor_at)
        {
            for (other_name, other) in atoms {
                let other = moved
                    .get(&(index, other_name.as_str()))
                    .copied()
                    .unwrap_or(*other);
                overlap = overlap
                    .max(radius + vdw_radius(other_name).unwrap_or(1.7) - distance(*at, other));
            }
        }
    }
    let ring = ["O5", "C1", "C2", "C3", "C4", "C5"]
        .map(|name| best.root[ROOT.iter().position(|n| *n == name).expect("a ring atom")]);
    Ok(Placement {
        anchor: anchor.clone(),
        chi1: dihedral(n, ca, cb, cg).to_degrees(),
        chi2: dihedral(ca, cb, cg, nd2).to_degrees(),
        phi: dihedral(cg, nd2, c1, o5).to_degrees(),
        side: best.side.map(v3),
        root: best.root.map(v3),
        neighbours: best
            .neighbours
            .iter()
            .map(|(index, name, at)| (residues[*index].id.clone(), name.clone(), v3(*at)))
            .collect(),
        candidates,
        chosen,
        agreement,
        overlap,
        amide_deviation: 180.0 - dihedral(cb, cg, nd2, c1).to_degrees().abs(),
        ring_theta: cremer_pople_theta(&ring),
    })
}

/// Residues with a heavy atom within `radius` of the anchor's CB, in runs of
/// at least three along the chain; the anchor's own run is kept whatever its length.
fn crop(
    residues: &[Residue],
    protein: &[Vec<(String, Vec3)>],
    anchor: usize,
    cb: Vec3,
    radius: f64,
) -> BTreeSet<usize> {
    let near = (0..residues.len())
        .filter(|index| {
            protein[*index]
                .iter()
                .any(|(_, at)| distance(*at, cb) < radius)
        })
        .collect::<Vec<_>>();
    let mut kept = BTreeSet::new();
    let mut run: Vec<usize> = Vec::new();
    let mut flush = |run: &mut Vec<usize>| {
        if run.len() >= 3 || run.contains(&anchor) {
            kept.extend(run.iter().copied());
        }
        run.clear();
    };
    for index in near {
        let continues = run.last().is_some_and(|last| {
            residues[*last].id.chain == residues[index].id.chain
                && residues[index].id.number - residues[*last].id.number == 1
        });
        if !continues {
            flush(&mut run);
        }
        run.push(index);
    }
    flush(&mut run);
    kept
}

/// Two packed side chains can land on top of each other (the packer takes
/// the likeliest rotamer of each residue on its own), and GlySys does not read
/// atoms closer than 0.8 Å. Residues that overlap another by less than 1 Å get
/// the side chain the structure came with back.
fn restore_overlapping(
    atoms: &mut [Vec<(String, Vec3)>],
    residues: &[Residue],
    kept: &BTreeSet<usize>,
    anchor: usize,
) {
    const MINIMUM: f64 = 1.0;
    for _ in 0..3 {
        let mut overlapping = BTreeSet::new();
        for first in kept.iter().filter(|index| **index != anchor) {
            for second in kept
                .iter()
                .filter(|index| *index > first && **index != anchor)
            {
                let close = atoms[*first].iter().any(|(_, a)| {
                    atoms[*second]
                        .iter()
                        .any(|(_, b)| distance(*a, *b) < MINIMUM)
                });
                if close {
                    overlapping.insert(*first);
                    overlapping.insert(*second);
                }
            }
        }
        let mut changed = false;
        for index in overlapping {
            if atoms[index] != residues[index].atoms {
                atoms[index] = residues[index].atoms.clone();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

struct Relaxed {
    energy: f64,
    side: [Vec3; 3],
    root: [Vec3; 14],
    /// (residue, atom name, position) of the neighbours' heavy side-chain atoms.
    neighbours: Vec<(usize, String, Vec3)>,
}

/// Push the candidate's atoms out of protein atoms closer than 2.2 Å, keeping
/// its internal distances: GlySys reads bonds from distances, so a candidate
/// inside the protein could not be parameterized as a glycan.
fn separate(mobile: &mut [Vec3], fixed: &[Vec3], fixed_side: &[Vec3]) {
    const MINIMUM: f64 = 2.2;
    let start = mobile.to_vec();
    let pairs = (0..mobile.len())
        .flat_map(|i| ((i + 1)..mobile.len()).map(move |j| (i, j)))
        .filter(|(i, j)| distance(start[*i], start[*j]) < 3.0)
        .map(|(i, j)| (i, j, distance(start[i], start[j])))
        .collect::<Vec<_>>();
    for _ in 0..400 {
        let mut worst = 0.0f64;
        for (i, atom) in mobile.iter_mut().enumerate() {
            // The amide's own three atoms may touch the anchor's backbone; the sugar may not touch anything.
            let against = if i < 3 { fixed_side } else { fixed };
            let mut push = Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            };
            for other in against {
                let d = distance(*atom, *other);
                if d < MINIMUM {
                    worst = worst.max(MINIMUM - d);
                    let scale = (MINIMUM - d) / d.max(1.0e-6);
                    push.x += (atom.x - other.x) * scale;
                    push.y += (atom.y - other.y) * scale;
                    push.z += (atom.z - other.z) * scale;
                }
            }
            atom.x += 0.3 * push.x;
            atom.y += 0.3 * push.y;
            atom.z += 0.3 * push.z;
        }
        for _ in 0..10 {
            for (i, j, length) in &pairs {
                let d = distance(mobile[*i], mobile[*j]);
                let scale = (d - length) / d.max(1.0e-9) * 0.5;
                let v = Vec3 {
                    x: (mobile[*j].x - mobile[*i].x) * scale,
                    y: (mobile[*j].y - mobile[*i].y) * scale,
                    z: (mobile[*j].z - mobile[*i].z) * scale,
                };
                mobile[*i].x += v.x;
                mobile[*i].y += v.y;
                mobile[*i].z += v.z;
                mobile[*j].x -= v.x;
                mobile[*j].y -= v.y;
                mobile[*j].z -= v.z;
            }
        }
        if worst < 0.02 {
            break;
        }
    }
}

/// The fallback of [`separate`]: the candidate moves as one rigid body away
/// from protein atoms closer than 2.0 Å.
fn separate_rigid(mobile: &mut [Vec3], fixed: &[Vec3], fixed_side: &[Vec3]) {
    const MINIMUM: f64 = 2.0;
    for _ in 0..300 {
        let mut push = [0.0f64; 3];
        let mut worst = 0.0f64;
        for (i, atom) in mobile.iter().enumerate() {
            let against = if i < 3 { fixed_side } else { fixed };
            for other in against {
                let d = distance(*atom, *other);
                if d < MINIMUM {
                    worst = worst.max(MINIMUM - d);
                    let scale = (MINIMUM - d) / d.max(1.0e-6);
                    push[0] += (atom.x - other.x) * scale;
                    push[1] += (atom.y - other.y) * scale;
                    push[2] += (atom.z - other.z) * scale;
                }
            }
        }
        if worst < 0.02 {
            break;
        }
        let length = (push[0] * push[0] + push[1] * push[1] + push[2] * push[2])
            .sqrt()
            .max(1.0e-9);
        let step = 1.5 / mobile.len() as f64 + 0.005 / length;
        for atom in mobile.iter_mut() {
            atom.x += push[0] * step;
            atom.y += push[1] * step;
            atom.z += push[2] * step;
        }
    }
}

fn pdb_line(
    record: &str,
    serial: usize,
    name: &str,
    residue: &str,
    chain: &str,
    number: i32,
    at: Vec3,
) -> String {
    let padded = if name.len() == 4 {
        name.to_string()
    } else {
        format!(" {name}")
    };
    let element = name
        .trim_start_matches(|c: char| c.is_ascii_digit())
        .chars()
        .next()
        .unwrap_or('C');
    format!(
        "{record:<6}{:>5} {padded:<4} {residue:>3} {}{number:>4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {element:>2}\n",
        serial % 100_000,
        chain.chars().next().unwrap_or('A'),
        at.x,
        at.y,
        at.z
    )
}

/// Chain letter of the sugar in the minimized system: one the protein does not use.
fn sugar_chain(residues: &[Residue]) -> String {
    let used = residues
        .iter()
        .map(|residue| residue.id.chain.as_str())
        .collect::<BTreeSet<_>>();
    "zyxwvutsrqponmlkjihgfedcba9876543210"
        .chars()
        .map(|c| c.to_string())
        .find(|c| !used.contains(c.as_str()))
        .unwrap_or_else(|| "z".into())
}

#[allow(clippy::too_many_arguments)]
fn relax_candidate(
    residues: &[Residue],
    atoms: &[Vec<(String, Vec3)>],
    anchor: usize,
    kept: &BTreeSet<usize>,
    near: &BTreeSet<usize>,
    side: &[V3; 3],
    root: &[V3; 14],
    options: &PlaceOptions,
    rigid: bool,
) -> Result<Relaxed, RelaxError> {
    let missing = |what: &str| RelaxError::Repair(format!("{what} is missing after preparation"));
    // The candidate, pushed out of anything it sits inside.
    let mut mobile = side
        .iter()
        .chain(root.iter())
        .map(|at| vec3(*at))
        .collect::<Vec<_>>();
    let mut fixed = Vec::new();
    let mut fixed_side = Vec::new();
    for index in kept {
        for (name, at) in &atoms[*index] {
            if *index == anchor {
                if ["N", "CA", "C", "O", "CB"].contains(&name.as_str()) {
                    fixed.push(*at);
                }
            } else {
                fixed.push(*at);
                fixed_side.push(*at);
            }
        }
    }
    if rigid {
        separate_rigid(&mut mobile, &fixed, &fixed_side);
    } else {
        separate(&mut mobile, &fixed, &fixed_side);
    }

    let chain = sugar_chain(residues);
    let mut text = String::new();
    let mut serial = 0;
    let mut line = |record: &str, name: &str, residue: &str, chain: &str, number: i32, at: Vec3| {
        serial += 1;
        text.push_str(&pdb_line(record, serial, name, residue, chain, number, at));
    };
    for index in kept {
        let id = &residues[*index].id;
        if *index == anchor {
            for name in ["N", "CA", "C", "O", "CB"] {
                if let Some((_, at)) = atoms[*index].iter().find(|(n, _)| n == name) {
                    line("ATOM", name, "ASN", &id.chain, id.number, *at);
                }
            }
            for (name, at) in ["CG", "ND2", "OD1"].iter().zip(&mobile[..3]) {
                line("ATOM", name, "ASN", &id.chain, id.number, *at);
            }
        } else {
            for (name, at) in &atoms[*index] {
                line(
                    "ATOM",
                    name,
                    &residues[*index].name,
                    &id.chain,
                    id.number,
                    *at,
                );
            }
        }
    }
    for (name, at) in ROOT.iter().zip(&mobile[3..]) {
        line("HETATM", name, "NAG", &chain, 1, *at);
    }
    text.push_str("END\n");

    let build = BuildOptions {
        repair: true,
        lone_residues: true,
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let system = SystemBuilder::new(build)?.prepare_pdb_str(&text)?;
    let residue_of = residue_of_atoms(&system);
    let system_atoms = system.atoms();
    let anchor_id = &residues[anchor].id;
    let index_of = |residue: &ResidueId, name: &str| {
        (0..system_atoms.len())
            .find(|atom| &residue_of[*atom] == residue && system_atoms[*atom].name() == name)
    };
    let sugar_id = ResidueId {
        chain: chain.clone(),
        number: 1,
        insertion_code: None,
    };
    let [cb, cg, nd2, od1] = ["CB", "CG", "ND2", "OD1"].map(|name| index_of(anchor_id, name));
    let (cb, cg, nd2, od1) = (
        cb.ok_or_else(|| missing("the anchor's CB"))?,
        cg.ok_or_else(|| missing("the anchor's CG"))?,
        nd2.ok_or_else(|| missing("the anchor's ND2"))?,
        od1.ok_or_else(|| missing("the anchor's OD1"))?,
    );
    let c1 = index_of(&sugar_id, "C1").ok_or_else(|| missing("the sugar's C1"))?;
    if !system.bonds().iter().any(
        |bond| matches!(bond.atoms(), [a, b] if (a == nd2 && b == c1) || (a == c1 && b == nd2)),
    ) {
        return Err(RelaxError::Repair(
            "the asparagine and the sugar are not bonded after preparation".into(),
        ));
    }
    let free_residues = near
        .iter()
        .filter(|index| kept.contains(index))
        .map(|index| residues[*index].id.clone())
        .collect::<BTreeSet<_>>();
    let is_hydrogen = |atom: usize| system_atoms[atom].element() == 1;
    let mut free = vec![false; system_atoms.len()];
    for atom in 0..system_atoms.len() {
        if is_hydrogen(atom) {
            continue;
        }
        free[atom] = residue_of[atom] == sugar_id
            || ((&residue_of[atom] == anchor_id || free_residues.contains(&residue_of[atom]))
                && !BACKBONE.contains(&system_atoms[atom].name()));
    }
    for bond in system.bonds() {
        let [a, b] = bond.atoms();
        if is_hydrogen(a) && !is_hydrogen(b) {
            free[a] = free[b];
        } else if is_hydrogen(b) && !is_hydrogen(a) {
            free[b] = free[a];
        }
    }
    let movable = (0..system_atoms.len())
        .filter(|atom| free[*atom])
        .collect::<Vec<_>>();
    let start = system.coordinates();
    let energy_options = EnergyOptions {
        obc2: Some(Obc2Options::default()),
        ..EnergyOptions::default()
    };
    let evaluator = EnergyEvaluator::new(&system, energy_options.clone())?.with_selection(
        AtomSelection::from_indices(system_atoms.len(), movable.iter().copied()),
    )?;
    let mut objective = RepairObjective {
        evaluator,
        start: &start,
        slot: {
            let mut slot = vec![usize::MAX; system_atoms.len()];
            for (offset, atom) in movable.iter().enumerate() {
                slot[*atom] = offset;
            }
            slot
        },
        movable: &movable,
        tethered: &[],
        heavy_restraint: 0.0,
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
        max_coordinate_step: Some(0.2),
        ..LbfgsConfig::default()
    };
    let outcome = lbfgs_minimize_with_progress(&mut objective, &initial, &lbfgs, |_| {})?;
    let finished = objective.coordinates(&outcome.point);
    // The energy that ranks the candidate: the whole minimized system, without the restraint.
    let energy = EnergyEvaluator::new(&system, energy_options)?
        .energy(&finished)?
        .components
        .total();
    if !energy.is_finite() {
        return Err(RelaxError::Repair(
            "the relaxed energy is not finite".into(),
        ));
    }
    // GLYCAM names the N-acetyl atoms differently.
    let glycam = |name: &str| {
        match name {
            "C7" => "C2N",
            "O7" => "O2N",
            "C8" => "CME",
            other => other,
        }
        .to_string()
    };
    let mut placed_root = [Vec3 {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    }; 14];
    for (slot, name) in ROOT.iter().enumerate() {
        let atom = index_of(&sugar_id, &glycam(name))
            .or_else(|| index_of(&sugar_id, name))
            .ok_or_else(|| missing("an atom of the sugar"))?;
        placed_root[slot] = finished[atom];
    }
    let mut neighbours = Vec::new();
    for index in near.iter().filter(|index| kept.contains(index)) {
        for (name, _) in atoms[*index]
            .iter()
            .filter(|(name, _)| !BACKBONE.contains(&name.as_str()))
        {
            if let Some(atom) = index_of(&residues[*index].id, name) {
                neighbours.push((*index, name.clone(), finished[atom]));
            }
        }
    }
    Ok(Relaxed {
        energy,
        side: [finished[cg], finished[nd2], finished[od1]],
        root: placed_root,
        neighbours,
    })
}

/// Write a placement into the protein: the asparagine's amide and the
/// neighbours' side chains go where they were relaxed, and each hydrogen
/// follows the heavy atom it sits on. The sugar itself is the builder's to add.
pub fn apply(structure: &mut Structure, placement: &Placement) -> Result<(), RelaxError> {
    let mut moves: BTreeMap<(ResidueId, String), Vec3> = BTreeMap::new();
    for (name, at) in ["CG", "ND2", "OD1"].iter().zip(placement.side) {
        moves.insert((placement.anchor.clone(), name.to_string()), vec3(at));
    }
    for (residue, name, at) in &placement.neighbours {
        moves.insert((residue.clone(), name.clone()), vec3(*at));
    }
    let touched = moves
        .keys()
        .map(|(residue, _)| residue.clone())
        .collect::<BTreeSet<_>>();
    let atoms = structure.atoms();
    let mut updates = Vec::new();
    for residue in &touched {
        let mine = atoms
            .iter()
            .filter(|atom| &atom.residue == residue)
            .collect::<Vec<_>>();
        let heavy = mine
            .iter()
            .filter(|atom| !is_hydrogen_atom(&atom.element, &atom.name))
            .collect::<Vec<_>>();
        for atom in &mine {
            if is_hydrogen_atom(&atom.element, &atom.name) {
                let Some(parent) = heavy.iter().min_by(|a, b| {
                    distance(a.position, atom.position)
                        .total_cmp(&distance(b.position, atom.position))
                }) else {
                    continue;
                };
                if let Some(target) = moves.get(&(residue.clone(), parent.name.clone())) {
                    updates.push((
                        atom.id,
                        Vec3 {
                            x: atom.position.x + target.x - parent.position.x,
                            y: atom.position.y + target.y - parent.position.y,
                            z: atom.position.z + target.z - parent.position.z,
                        },
                    ));
                }
            } else if let Some(target) = moves.get(&(residue.clone(), atom.name.clone())) {
                updates.push((atom.id, *target));
            }
        }
    }
    structure.set_atom_positions(updates)?;
    Ok(())
}

impl Placement {
    /// The builder's two attachment angles for this pose: φ (CG–ND2–C1–O5)
    /// and ψ (CB–CG–ND2–C1), degrees.
    pub fn linkage_angles(&self, cb: [f64; 3]) -> (f64, f64) {
        let [cg, nd2, _] = self.side.map(vec3);
        let c1 = vec3(self.root[0]);
        let o5 = vec3(self.root[ROOT.iter().position(|name| *name == "O5").expect("O5")]);
        (
            dihedral(cg, nd2, c1, o5).to_degrees(),
            dihedral(vec3(cb), cg, nd2, c1).to_degrees(),
        )
    }
}
