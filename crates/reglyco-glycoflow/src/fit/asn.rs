//! The asparagine side chain of an N-linked site: the rebuild under the glycan (trial side chains,
//! their link, ring and face checks) and the link geometry at ND2.

use glysys::{ResidueId, Structure, Vec3};

use crate::cartesian::LinkRestraint;
use crate::ensemble::superpose;
use crate::problem::{SiteProblem, V3};
use crate::sidechain::{AsnSideChain, asn_side_chains};
use crate::workflow::SiteFit;

use super::{Error, atom_at, distance};

/// Grid of the side-chain torsions of a rebuilt asparagine (degrees).
pub(super) const ASN_STEP: f64 = 10.0;
/// Rebuilt side chains tried at one site.
pub(super) const ASN_TRIALS: usize = 2;
/// Two trials are at least this far apart in chi1 (degrees).
pub(super) const ASN_APART: f64 = 60.0;
/// Standard deviation (degrees) of the link torsion in the refit of a glycan moved under a rebuilt
/// side chain: the final refinement weights the map up to 32 times, and a link held as loosely as
/// in the fit itself (10 deg) is then turned back into the density the glycan left.
pub(super) const ASN_AMIDE_SD: f64 = 2.0;
/// Reach (A) of the side chains tried under a glycan that moves, their number and how far apart
/// in chi1 (degrees) two of them are at least.
pub(super) const ASN_REACH_MOVED: f64 = 3.0;
pub(super) const ASN_TRIALS_MOVED: usize = 4;
pub(super) const ASN_APART_MOVED: f64 = 20.0;
/// Closest approach of a rebuilt carbon, and of a rebuilt N or O, to the atoms around (A).
pub(super) const ASN_CONTACT: [f64; 2] = [3.0, 2.6];
/// The link of a rebuilt side chain in the refits of the rebuild and in every fit after it: the
/// ND2-C1 bond and the CG-ND2-C1 angle held as such, as stiffly as the link torsion of a moved
/// glycan (`ASN_AMIDE_SD`), and kept within 0.05 A and 6 deg by the data-weighted refinement.
/// Without it the CG-C1 distance alone holds the angle; that distance is longest, and flat, with
/// C1 in line with CG and ND2, and the 2-deg link torsion pushed C1 there in the published v2 run
/// (CG-ND2-C1 near 180 deg, ND2-C1 down to 1.34 A, psi "trans" only by measure).
/// `PDBWIDE_ASN_LINK=0` switches this and the check below off (the published v2 behaviour).
pub(super) const ASN_LINK: LinkRestraint = LinkRestraint {
    sd_bond: 0.02,
    sd_angle: 2.0,
    max_bond: 0.05,
    max_angle: 6.0,
};
/// The link at the asparagine as the run checks it: ND2-C1 (A) and CG-ND2-C1 (degrees) within
/// these (ideal 1.45 A, 123 deg). A rebuild whose refit leaves it outside is not taken; a model
/// left outside is refined once more with the link held (step 6), and flagged if it stays outside.
pub(super) const ASN_LINK_BOND: (f64, f64) = (1.30, 1.65);
pub(super) const ASN_LINK_ANGLE: (f64, f64) = (108.0, 138.0);
/// Standard deviation (degrees) of the ring torsions in the refits of a rebuilt side chain when the
/// rings are held there (`PDBWIDE_ASN_RING=hold|both`): as stiff as the link they work against.
pub(super) const ASN_RING_SD: f64 = 2.0;
/// A ring of a rebuild refit is off its chair beyond this (Cremer-Pople theta from the chair,
/// degrees) when the fit before had it within: the refit is refused (`AsnRing::refuses`).
pub(super) const ASN_RING_THETA: f64 = 20.0;
/// The largest loss of log-likelihood a rebuild refit may cost against the fit on the deposited
/// side chain (the likelihood-ratio bound for one parameter at p = 0.05, as the floor of the other
/// anchors), besides no residue in density losing more than DENSITY_LOSS of it.
pub(super) const ASN_NEVER_WORSE: f64 = 2.0;

/// What a refit of a rebuilt side chain may do to the rings (`PDBWIDE_ASN_RING`). With the link
/// held as a bond, an angle and a stiff link torsion, a glycan moved under the side chain took the
/// strain into the root ring (Cremer-Pople theta 30-35 deg at 179 sites of v2asn, the bend at C1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AsnRing {
    /// a refit with a ring off its chair that the fit before had on it is not taken (the default)
    Refuse,
    /// the rings held at `ASN_RING_SD` in the refits
    Hold,
    /// both
    Both,
    /// neither (v2asn)
    Off,
}

impl AsnRing {
    /// The rule named `name` (`refuse`, `hold`, `both` or `off`).
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "refuse" => Self::Refuse,
            "hold" => Self::Hold,
            "both" => Self::Both,
            "off" => Self::Off,
            _ => return None,
        })
    }
    pub(super) fn holds(self) -> bool {
        matches!(self, Self::Hold | Self::Both)
    }
    pub(super) fn refuses(self) -> bool {
        matches!(self, Self::Refuse | Self::Both)
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::Hold => "hold",
            Self::Both => "both",
            Self::Off => "off",
        }
    }
}

/// ND2-C1 (A) and CG-ND2-C1 (degrees) of the selected model of a fit (C1 of the root against the
/// link atom and A1 of its site, which are the rebuilt ones in a fit on a rebuilt side chain).
pub(super) fn asn_link_geometry(fit: &SiteFit) -> (f64, f64) {
    link_at(&fit.problem, &fit.outcome.basins[fit.outcome.best].x)
}

/// [`asn_link_geometry`] of the coordinates `x` of a problem.
pub(super) fn link_at(p: &SiteProblem, x: &[V3]) -> (f64, f64) {
    let [_, cg, nd2] = p.anchor;
    link_of(cg, nd2, x[p.c1])
}

/// ND2-C1 (A) and CG-ND2-C1 (degrees).
pub(super) fn link_of(cg: V3, nd2: V3, c1: V3) -> (f64, f64) {
    let (u, v) = (
        [cg[0] - nd2[0], cg[1] - nd2[1], cg[2] - nd2[2]],
        [c1[0] - nd2[0], c1[1] - nd2[1], c1[2] - nd2[2]],
    );
    let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let sine = (cross[0].powi(2) + cross[1].powi(2) + cross[2].powi(2)).sqrt();
    (distance(c1, nd2), sine.atan2(dot).to_degrees())
}

/// The configuration at the anomeric carbon of the root as the link atom makes it: the signed
/// volume (O5 - C1) . ((C2 - C1) x (link - C1)), positive for a beta-D (or alpha-L) root, and
/// whether that is the root's label (`token`, e.g. DGlcpNAcb). A refit of a glycan moved under a
/// rebuilt side chain can bond the link atom to C1 from the other face while the residue keeps its
/// name: an alpha-configured GlcNAc labelled beta (v2asn: about 10% of the rebuilt sites; the
/// bond, the angle and psi_N said nothing of it). None where an atom is missing.
pub(super) fn root_face(p: &SiteProblem, x: &[V3], token: &str) -> Option<(f64, bool)> {
    let at = |name: &str| {
        (0..p.n_atoms)
            .find(|&i| p.glycan.res_paths[i] == "r" && p.glycan.atom_names[i] == name)
            .map(|i| x[i])
    };
    let (c1, o5, c2) = (at("C1")?, at("O5")?, at("C2")?);
    let link = p.anchor[2];
    let d = |a: V3| [a[0] - c1[0], a[1] - c1[1], a[2] - c1[2]];
    let (u, v, w) = (d(o5), d(c2), d(link));
    let volume = u[0] * (v[1] * w[2] - v[2] * w[1])
        + u[1] * (v[2] * w[0] - v[0] * w[2])
        + u[2] * (v[0] * w[1] - v[1] * w[0]);
    let positive = token.starts_with('D') == token.ends_with('b');
    Some((volume, (volume > 0.0) == positive))
}

/// Whether a link (`asn_link_geometry`) is within `ASN_LINK_BOND` and `ASN_LINK_ANGLE`.
pub(super) fn link_ok(link: (f64, f64)) -> bool {
    asn_link_error(link).is_none()
}

/// The measure of a link outside `ASN_LINK_BOND` or `ASN_LINK_ANGLE` (the bond first, as at the
/// other anchors), with its value.
pub(super) fn asn_link_error((bond, angle): (f64, f64)) -> Option<(&'static str, f64)> {
    if !(ASN_LINK_BOND.0..=ASN_LINK_BOND.1).contains(&bond) {
        Some(("bond", bond))
    } else if !(ASN_LINK_ANGLE.0..=ASN_LINK_ANGLE.1).contains(&angle) {
        Some(("angle", angle))
    } else {
        None
    }
}

/// Side chains of the asparagine of a fitted site that would put a trans link within `reach` of
/// C1 of the fitted glycan, the nearest first, each with that distance; none of them in contact
/// with the rest of the structure.
pub(super) fn side_chains_under(
    fit: &SiteFit,
    structure: &Structure,
    residue: &ResidueId,
    reach: f64,
) -> Vec<(f64, AsnSideChain)> {
    let at = |name: &str| atom_at(structure, residue, name);
    let (Some(n), Some(ca), Some(cb), Some(c), Some(o)) =
        (at("N"), at("CA"), at("CB"), at("C"), at("O"))
    else {
        return Vec::new();
    };
    let p = &fit.problem;
    let x = &fit.outcome.basins[fit.outcome.best].x;
    let Some(c1) = (0..p.n_atoms)
        .find(|&i| p.glycan.res_paths[i] == "r" && p.glycan.atom_names[i] == "C1")
        .map(|i| x[i])
    else {
        return Vec::new();
    };
    // the atoms around, without the residue itself
    let around: Vec<V3> = fit
        .site
        .environment
        .iter()
        .filter(|a| {
            !(a.is_identity() && a.chain == residue.chain && a.residue_number == residue.number)
        })
        .map(|a| a.position)
        .filter(|x| distance(*x, cb) < 8.0)
        .collect();
    let free = |s: &AsnSideChain| {
        let clear = |x: V3, d: f64| around.iter().all(|a| distance(x, *a) >= d);
        clear(s.cg, ASN_CONTACT[0])
            && clear(s.od1, ASN_CONTACT[1])
            && clear(s.nd2, ASN_CONTACT[1])
            // its own backbone
            && [n, c].iter().all(|b| distance(s.cg, *b) >= 2.75)
            && [n, c, o]
                .iter()
                .all(|b| distance(s.od1, *b) >= 2.6 && distance(s.nd2, *b) >= 2.6)
    };
    let mut all: Vec<(f64, AsnSideChain)> = asn_side_chains(n, ca, cb, ASN_STEP)
        .into_iter()
        .map(|s| (distance(s.c1, c1), s))
        .filter(|(d, s)| *d <= reach && free(s))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    all
}

/// The first of `all`, and the next ones that are another rotamer than those taken.
pub(super) fn trials(
    all: &[(f64, AsnSideChain)],
    n: usize,
    apart: f64,
) -> Vec<(f64, AsnSideChain)> {
    let apart = |a: f64, b: f64| ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs() >= apart;
    let mut taken: Vec<(f64, AsnSideChain)> = Vec::new();
    for (d, s) in all {
        if taken.len() < n && taken.iter().all(|(_, t)| apart(t.chi1, s.chi1)) {
            taken.push((*d, *s));
        }
    }
    taken
}

/// A placed glycan moved as a rigid body under a rebuilt side chain: C1 goes to `to`, where a trans
/// link puts it, and the rotation about it leaves the atoms that count as close as it can to where
/// they were. A refinement from the fitted coordinates themselves starts with C1 off the link
/// (the nearest trans link is 1 to 2.5 A from C1 of a cis one) and ends cis again.
pub(super) fn moved_under(x: &[V3], keep: &[bool], c1: usize, to: V3) -> Vec<V3> {
    let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let neg = |a: V3| [-a[0], -a[1], -a[2]];
    // both sets with their mirror images through the pivot: the superposition is then the
    // rotation about the pivot alone
    let (mut p, mut q) = (Vec::new(), Vec::new());
    for i in (0..keep.len()).filter(|&i| keep[i] && i != c1) {
        let (a, b) = (sub(x[i], x[c1]), sub(x[i], to));
        p.extend([a, neg(a)]);
        q.extend([b, neg(b)]);
    }
    if p.len() < 6 {
        return x
            .iter()
            .map(|v| [0, 1, 2].map(|k| v[k] + to[k] - x[c1][k]))
            .collect();
    }
    let (r, _) = superpose(&p, &q);
    x.iter()
        .map(|v| {
            let d = sub(*v, x[c1]);
            [0, 1, 2].map(|i| r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2] + to[i])
        })
        .collect()
}

/// The protein with atoms of the side chain of the asparagine at `atoms`.
pub(super) fn with_side_chain(
    protein: &Structure,
    residue: &ResidueId,
    atoms: &[(&str, V3)],
) -> Result<Structure, Error> {
    let mut rebuilt = protein.clone();
    for &(name, x) in atoms {
        let id = rebuilt
            .find_atom(residue, name)
            .ok_or("asparagine without its side chain")?;
        let position = Vec3 {
            x: x[0],
            y: x[1],
            z: x[2],
        };
        rebuilt.set_atom_position(id, position)?;
    }
    Ok(rebuilt)
}
