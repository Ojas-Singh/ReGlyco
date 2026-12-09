//! The glycosylated asparagine as internal coordinates: its side chain and
//! the GlcNAc bonded to it, built outward from the backbone's N, CA and CB.
//!
//! Six torsions are free: χ1 (N–CA–CB–CG), χ2 (CA–CB–CG–ND2), ψ (unused for
//! asparagine: the amide is trans), the glycosidic φ (CG–ND2–C1–O5), the
//! N-acetyl torsion and the C5–C6 torsion ω. Bond lengths and angles are the
//! medians of the PDB-wide refit, and the sugar is one rigid ⁴C₁ chair.

use std::sync::OnceLock;

use crate::geometry::{V3, add, angle, dihedral, extend, frame3, norm, row_times, sub};

/// Atoms of the anchor's side chain, in the order [`build`] returns them.
pub const SIDE: [&str; 3] = ["CG", "ND2", "OD1"];
/// Atoms of the first sugar, in the order [`build`] returns them.
pub const ROOT: [&str; 14] = [
    "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "N2", "O3", "O4", "O5", "O6", "O7",
];
/// The rigid template's atoms.
const CORE: [&str; 10] = ["C1", "C2", "C3", "C4", "C5", "O5", "N2", "O3", "O4", "C6"];

/// Free torsions of a candidate: χ1, χ2, ψ, φ, N-acetyl, ω (radians).
pub type Free = [f64; 6];

#[derive(Debug, serde::Deserialize)]
struct Raw {
    b_g: f64,
    a_g: f64,
    b_d: f64,
    a_d: f64,
    b_link: f64,
    theta0: f64,
    planar: f64,
    rigid_xyz: Vec<V3>,
    chair: Vec<V3>,
    a_x: f64,
    b_c6_o6: f64,
    a_c5_c6_o6: f64,
    b_n2_c7: f64,
    a_c2_n2_c7: f64,
    b_c7_o7: f64,
    a_n2_c7_o7: f64,
    t_o7: f64,
    b_c7_c8: f64,
    a_n2_c7_c8: f64,
    t_c8: f64,
    grid: RawGrid,
}

#[derive(Debug, serde::Deserialize)]
pub(crate) struct RawGrid {
    pub wells: [f64; 3],
    pub chi1_offsets: Vec<f64>,
    pub chi2: Vec<f64>,
    pub phi: Vec<f64>,
    pub nac: f64,
    pub omega: f64,
}

/// Geometry of (Asn, GlcNAc), read once from the exported table.
pub(crate) struct Geometry {
    raw: Raw,
    b_c1_o5: f64,
    b_o5_c5: f64,
    a_c1_o5_c5: f64,
    twist0: f64,
    /// Template C1, O5, C5 and the frame they span.
    triple: [V3; 3],
    triple_frame: [V3; 3],
}

impl Geometry {
    pub(crate) fn get() -> &'static Geometry {
        static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
        GEOMETRY.get_or_init(|| {
            let raw: Raw = serde_json::from_str(include_str!("../tables/asn_glcnac_geometry.json"))
                .expect("the bundled geometry table is valid");
            let core =
                |name: &str| raw.chair[CORE.iter().position(|n| *n == name).expect("a core atom")];
            let (c1, o5, c5) = (core("C1"), core("O5"), core("C5"));
            // The ideal link atom in the template's frame.
            let x_ideal = [raw.a_x.cos(), raw.a_x.sin(), 0.0];
            Geometry {
                b_c1_o5: norm(sub(o5, c1)),
                b_o5_c5: norm(sub(c5, o5)),
                a_c1_o5_c5: angle(c1, o5, c5),
                twist0: dihedral(x_ideal, c1, o5, c5),
                triple: [c1, o5, c5],
                triple_frame: frame3(c1, o5, c5),
                raw,
            }
        })
    }

    pub(crate) fn grid(&self) -> &RawGrid {
        &self.raw.grid
    }
}

/// Side chain (CG, ND2, OD1) and first sugar ([`ROOT`] order) of one
/// candidate, from the anchor's N, CA, CB and its free torsions.
pub fn build(anchor: [V3; 3], free: &Free) -> ([V3; 3], [V3; 14]) {
    let g = Geometry::get();
    let r = &g.raw;
    let [n, ca, cb] = anchor;
    let cg = extend(n, ca, cb, r.b_g, r.a_g, free[0]);
    let nd2 = extend(ca, cb, cg, r.b_d, r.a_d, free[1]);
    // OD1 is rigid in the frame of (CB, CG, ND2).
    let od1 = add(cg, row_times(r.rigid_xyz[0], &frame3(cb, cg, nd2)));
    let c1 = extend(cb, cg, nd2, r.b_link, r.theta0, r.planar);
    let o5 = extend(cg, nd2, c1, g.b_c1_o5, r.a_x, free[3]);
    let c5 = extend(nd2, c1, o5, g.b_o5_c5, g.a_c1_o5_c5, g.twist0);
    // The rigid chair from its (C1, O5, C5) frame: template frame transposed, times the built frame.
    let built = frame3(c1, o5, c5);
    let mut rotation = [[0.0; 3]; 3];
    for (i, row) in rotation.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = (0..3).map(|k| g.triple_frame[k][i] * built[k][j]).sum();
        }
    }
    let core = |name: &str| {
        let template = r.chair[CORE.iter().position(|n| *n == name).expect("a core atom")];
        add(row_times(sub(template, g.triple[1]), &rotation), o5)
    };
    let (c2, n2, c6) = (core("C2"), core("N2"), core("C6"));
    let (rc1, rc5, ro5) = (core("C1"), core("C5"), core("O5"));
    let c7 = extend(rc1, c2, n2, r.b_n2_c7, r.a_c2_n2_c7, free[4]);
    let o7 = extend(c2, n2, c7, r.b_c7_o7, r.a_n2_c7_o7, r.t_o7);
    let c8 = extend(c2, n2, c7, r.b_c7_c8, r.a_n2_c7_c8, r.t_c8);
    let o6 = extend(ro5, rc5, c6, r.b_c6_o6, r.a_c5_c6_o6, free[5]);
    (
        [cg, nd2, od1],
        [
            rc1,
            c2,
            core("C3"),
            core("C4"),
            rc5,
            c6,
            c7,
            c8,
            n2,
            core("O3"),
            core("O4"),
            ro5,
            o6,
            o7,
        ],
    )
}

/// Index of an atom in [`ROOT`].
pub fn root_index(name: &str) -> usize {
    ROOT.iter().position(|n| *n == name).expect("a root atom")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::distance;

    #[test]
    fn the_built_residue_has_its_internal_coordinates() {
        let anchor = [[0.0, 0.0, 0.0], [1.46, 0.0, 0.0], [2.0, 1.43, 0.1]];
        let free = [-1.1, 2.9, 0.0, -1.66, 1.88, -1.13];
        let (side, root) = build(anchor, &free);
        let [cg, nd2, od1] = side;
        assert!((dihedral(anchor[0], anchor[1], anchor[2], cg) - free[0]).abs() < 1e-9);
        assert!((dihedral(anchor[1], anchor[2], cg, nd2) - free[1]).abs() < 1e-9);
        // A planar amide: OD1 opposite ND2, the sugar trans to CB.
        assert!((dihedral(anchor[1], anchor[2], cg, od1) - free[1]).abs() > 3.0);
        let c1 = root[root_index("C1")];
        assert!((dihedral(anchor[2], cg, nd2, c1).abs() - std::f64::consts::PI).abs() < 1e-9);
        assert!((dihedral(cg, nd2, c1, root[root_index("O5")]) - free[3]).abs() < 1e-9);
        assert!((distance(nd2, c1) - 1.44).abs() < 0.03);
        // Every ring bond has a covalent length.
        for (a, b) in [
            ("C1", "C2"),
            ("C2", "C3"),
            ("C3", "C4"),
            ("C4", "C5"),
            ("C5", "O5"),
            ("O5", "C1"),
            ("C5", "C6"),
            ("C2", "N2"),
            ("N2", "C7"),
        ] {
            let d = distance(root[root_index(a)], root[root_index(b)]);
            assert!((1.3..1.6).contains(&d), "{a}-{b} {d}");
        }
    }
}
