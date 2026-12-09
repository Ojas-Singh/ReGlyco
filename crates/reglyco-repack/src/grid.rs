//! The candidate poses of a glycosylated asparagine: a grid over χ1, χ2 and
//! the glycosidic φ, everything else at its most common value.

use crate::geometry::V3;
use crate::glyco::{Free, Geometry, build};

/// The three χ1 wells the candidates sample around (gauche−, trans, gauche+), in radians.
pub fn wells() -> [f64; 3] {
    Geometry::get().grid().wells
}

/// The candidates: ten χ1 values (each well and 12° either side, then the
/// packer's own χ1, or the trans well when there is none) × 24 χ2 values
/// (every 15°) × three φ values. 720 poses, χ1 outermost.
pub fn candidates(packer_chi1: Option<f64>) -> Vec<Free> {
    let grid = Geometry::get().grid();
    let mut chi1 = Vec::with_capacity(10);
    for well in grid.wells {
        for offset in &grid.chi1_offsets {
            chi1.push(well + offset);
        }
    }
    chi1.push(
        packer_chi1
            .filter(|chi| chi.is_finite())
            .unwrap_or(grid.wells[1]),
    );
    let mut out = Vec::with_capacity(chi1.len() * grid.chi2.len() * grid.phi.len());
    for a in &chi1 {
        for b in &grid.chi2 {
            for c in &grid.phi {
                out.push([*a, *b, 0.0, *c, grid.nac, grid.omega]);
            }
        }
    }
    out
}

/// A built candidate: its side chain (CG, ND2, OD1) and first sugar.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub free: Free,
    pub side: [V3; 3],
    pub root: [V3; 14],
}

/// Build every candidate on the anchor's N, CA, CB.
pub fn poses(anchor: [V3; 3], candidates: &[Free]) -> Vec<Pose> {
    candidates
        .iter()
        .map(|free| {
            let (side, root) = build(anchor, free);
            Pose {
                free: *free,
                side,
                root,
            }
        })
        .collect()
}

/// Which χ1 well of [`wells`] an angle is nearest to.
pub fn well_of(chi1: f64) -> usize {
    let wells = wells();
    (0..3)
        .max_by(|a, b| {
            (chi1 - wells[*a])
                .cos()
                .total_cmp(&(chi1 - wells[*b]).cos())
        })
        .expect("three wells")
}
