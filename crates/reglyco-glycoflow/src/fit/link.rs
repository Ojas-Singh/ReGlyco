//! The link between the anchor and the root of the glycan: its checks at every anchor, the anomer
//! labels the deposit's geometry contradicts, and the chemistry errors the deposit floor weighs.

use std::collections::BTreeSet;

use glysys::{ResidueId, Structure};

use crate::GlycoflowModel;
use crate::known::GeometryError;
use crate::problem::{V3, dihedral};
use crate::site::DepositedGlycan;
use crate::workflow::SiteFit;

use super::{atom_at, distance};

/// A bond at the link atom further than this (A) from the anchor's value is a link error, and so
/// is an angle further than [`LINK_ANGLE_TOLERANCE`] (degrees): outside the spread of the deposits
/// of the anchor (O-links 1.30 to 1.54 A from the 1st to the 99th percentile of 2,163 sites).
pub(super) const LINK_BOND_TOLERANCE: f64 = 0.25;
pub(super) const LINK_ANGLE_TOLERANCE: f64 = 25.0;
/// The model's own link is held tighter: an angle further than this (degrees) from the anchor's
/// value is refined with the link held (step 6) and flagged when it stays so; the deposit's errors
/// and the chemistry the deposit floor weighs keep [`LINK_ANGLE_TOLERANCE`]. The half-width of the
/// Asn check (`ASN_LINK_ANGLE`, 108-138 deg about 123). `FitOptions::model_link_angle` sets it (25: as
/// covalent-2).
pub(super) const MODEL_LINK_ANGLE_TOLERANCE: f64 = 15.0;
/// C1 further than this (degrees) from the plane of a planar link (the Trp indole) is a link error,
/// as in the deposit checks (GlycoFlow `deposition.PLANE_LIMIT`).
pub(super) const PLANE_TOLERANCE: f64 = 30.0;

/// What is wrong with the link of a site on an anchor other than Asn (whose cis amide the caller
/// checks as before): C1 out of the plane of a planar link (`plane`, degrees from it), else the bond
/// (`bond`, A) or the angle (`angle`, degrees) at the link atom far from the anchor's values.
pub(super) fn link_error(
    anchor: &crate::anchor::Anchor,
    psi: f64,
    bond: Option<f64>,
    angle: Option<f64>,
) -> Option<(&'static str, f64)> {
    link_error_within(anchor, psi, bond, angle, LINK_ANGLE_TOLERANCE)
}

/// [`link_error`] with the angle tolerance `angle_tolerance` (degrees).
pub(super) fn link_error_within(
    anchor: &crate::anchor::Anchor,
    psi: f64,
    bond: Option<f64>,
    angle: Option<f64>,
    angle_tolerance: f64,
) -> Option<(&'static str, f64)> {
    if let Some(off) = off_plane(anchor, psi).filter(|off| *off > PLANE_TOLERANCE) {
        return Some(("plane", off));
    }
    if let Some(b) = bond.filter(|b| (b - anchor.bond).abs() > LINK_BOND_TOLERANCE) {
        return Some(("bond", b));
    }
    angle
        .filter(|a| (a - anchor.angle).abs() > angle_tolerance)
        .map(|a| ("angle", a))
}

/// How far (degrees) psi is from the plane of a planar link; None for the links without one.
pub(super) fn off_plane(anchor: &crate::anchor::Anchor, psi: f64) -> Option<f64> {
    match anchor.torsion {
        crate::anchor::LinkTorsion::Planar { centre } => {
            let d = (psi - centre).rem_euclid(360.0);
            Some(d.min(360.0 - d))
        }
        crate::anchor::LinkTorsion::Free => None,
    }
}

/// The bond (A) and the angle (degrees) at the link atom between the anchor atoms B and link and
/// the anomeric carbon of the root.
pub(super) fn link_geometry(
    b: Option<V3>,
    link: Option<V3>,
    c1: Option<V3>,
) -> (Option<f64>, Option<f64>) {
    let (Some(link), Some(c1)) = (link, c1) else {
        return (None, None);
    };
    let bond = distance(link, c1);
    let angle = b.map(|b| {
        let u = [b[0] - link[0], b[1] - link[1], b[2] - link[2]];
        let v = [c1[0] - link[0], c1[1] - link[1], c1[2] - link[2]];
        let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let cos = dot / (distance(b, link) * bond).max(1e-9);
        cos.clamp(-1.0, 1.0).acos().to_degrees()
    });
    (Some(bond), angle)
}

/// The anomeric carbon of a residue token (C2 for the ulosonic acids).
pub(super) fn anomeric_carbon(token: &str) -> &'static str {
    if ["Neu", "KDN", "KDO", "Kdn", "Kdo"]
        .iter()
        .any(|k| token.contains(k))
    {
        "C2"
    } else {
        "C1"
    }
}

/// What is wrong with the link of a placed glycan at an anchor other than Asn ([`link_error`]),
/// measured on the coordinates `x` of the fit's problem.
pub(super) fn model_link_error(fit: &SiteFit, x: &[V3]) -> Option<(&'static str, f64)> {
    model_link_error_within(fit, x, LINK_ANGLE_TOLERANCE)
}

/// [`model_link_error`] with the angle tolerance `angle_tolerance` (degrees).
pub(super) fn model_link_error_within(
    fit: &SiteFit,
    x: &[V3],
    angle_tolerance: f64,
) -> Option<(&'static str, f64)> {
    let anchor = crate::anchor::anchor(&fit.site.residue_name)?;
    if anchor.residue == "ASN" {
        return None;
    }
    let p = &fit.problem;
    let [a, b, l] = p.anchor;
    let c1 = x[p.c1];
    let (bond, angle) = link_geometry(Some(b), Some(l), Some(c1));
    link_error_within(
        anchor,
        dihedral(a, b, l, c1).to_degrees(),
        bond,
        angle,
        angle_tolerance,
    )
}

/// The tree paths of the deposited residues whose anomer label the deposit's own geometry
/// contradicts (`deposition::check`: the signed volume at the anomeric carbon against GlycoFlow's
/// template of the labels), at a site of `anchor_residue`.
pub(super) fn anomer_mismatches(
    model: &GlycoflowModel,
    structure: &Structure,
    residue: &ResidueId,
    anchor_residue: &str,
    deposited: &DepositedGlycan,
    sequence: &str,
) -> BTreeSet<String> {
    let Some(anchor) = crate::anchor::anchor(anchor_residue) else {
        return BTreeSet::new();
    };
    let at = |name: &str| atom_at(structure, residue, name);
    let (Some(a), Some(b), Some(l)) = (
        at(anchor.atoms[0]),
        at(anchor.atoms[1]),
        at(anchor.atoms[2]),
    ) else {
        return BTreeSet::new();
    };
    let Ok(built) = model.library.build(sequence, None) else {
        return BTreeSet::new();
    };
    let Some((template, root_link)) = crate::deposition::reference_template(&built) else {
        return BTreeSet::new();
    };
    crate::deposition::check(deposited, &[a, b, l], anchor.torsion, &template, root_link)
        .anomer_mismatch
        .into_iter()
        .map(|m| m.path)
        .collect()
}

/// The chemistry errors of a glycan's coordinates that the deposit floor weighs (an N-acetyl group
/// cis, a ring off its chair, the link off its geometry), as `kind path` strings.
pub(super) fn chemistry_errors(
    errors: &[(String, GeometryError)],
    link: Option<(&'static str, f64)>,
) -> Vec<String> {
    let mut out: Vec<String> = errors
        .iter()
        .map(|(path, e)| match e {
            GeometryError::Acetyl(_) => format!("acetyl {path}"),
            GeometryError::Ring(_) => format!("ring {path}"),
        })
        .collect();
    if let Some((measure, _)) = link {
        out.push(format!("link r ({measure})"));
    }
    out
}

/// Margin (objective units) within which the deposit floor prefers a model that mends the
/// deposit's chemistry to a deposit that scores a little better (`PDBWIDE_FLOOR_TOLERANCE`), and
/// by which a deposit's anomer label must lose to the other anomer in the map (log-likelihood) to
/// be changed: the search noise between seeds is below 1 unit at 95% of sites, and 2 units of
/// log-likelihood is the likelihood-ratio bound for one parameter at p = 0.05 (3.84 / 2).
pub(super) const FLOOR_TOLERANCE: f64 = 2.0;

/// Resolution limits (A) of the anomer test by method, and the largest deposited glycan (residues)
/// it decides for: beyond them the label stays (the test's numbers are recorded all the same). In
/// the run covalent-2 without them, the map chose the other anomer at 6R0X E:73 (3.13 A, against
/// the alpha of a mucin GalNAc) and 1L3W A:316 (3.08 A), and at 21XK A:1 (37 residues) the two
/// fits differed by 297 log-likelihood units, a difference of two searches.
pub(super) const ANOMER_MAX_RES_XRAY: f64 = 3.0;
pub(super) const ANOMER_MAX_RES_EM: f64 = 3.5;
pub(super) const ANOMER_MAX_RESIDUES: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anchor::anchor;

    #[test]
    fn link_errors_of_the_other_anchors() {
        let trp = anchor("TRP").unwrap();
        let ser = anchor("SER").unwrap();
        let cys = anchor("CYS").unwrap();
        // C1 in the indole plane (either side of 0) is fine, 45 deg out of it is not
        assert_eq!(off_plane(trp, -10.0), Some(10.0));
        assert_eq!(off_plane(trp, 350.0).map(|x| x.round()), Some(10.0));
        assert!(link_error(trp, 12.0, Some(trp.bond), Some(trp.angle)).is_none());
        assert_eq!(
            link_error(trp, 45.0, Some(trp.bond), Some(trp.angle)).map(|e| e.0),
            Some("plane")
        );
        // an O-link has no plane: any psi, but the bond and the angle at the link atom
        assert_eq!(off_plane(ser, 37.0), None);
        assert!(link_error(ser, 37.0, Some(1.43), Some(116.0)).is_none());
        assert_eq!(
            link_error(ser, 37.0, Some(1.80), Some(116.0)).map(|e| e.0),
            Some("bond")
        );
        assert_eq!(
            link_error(ser, 37.0, Some(1.43), Some(150.0)).map(|e| e.0),
            Some("angle")
        );
        // an S-link is longer
        assert!(link_error(cys, 90.0, Some(1.80), Some(101.0)).is_none());
        assert_eq!(
            link_error(cys, 90.0, Some(1.45), Some(101.0)).map(|e| e.0),
            Some("bond")
        );
    }

    #[test]
    fn link_geometry_and_anomeric_carbon() {
        let (bond, angle) = link_geometry(
            Some([1.0, 0.0, 0.0]),
            Some([0.0, 0.0, 0.0]),
            Some([0.0, 1.5, 0.0]),
        );
        assert!((bond.unwrap() - 1.5).abs() < 1e-12);
        assert!((angle.unwrap() - 90.0).abs() < 1e-9);
        assert_eq!(link_geometry(None, Some([0.0; 3]), None), (None, None));
        assert_eq!(anomeric_carbon("DNeup5Aca"), "C2");
        assert_eq!(anomeric_carbon("DGalpNAca"), "C1");
    }
}
