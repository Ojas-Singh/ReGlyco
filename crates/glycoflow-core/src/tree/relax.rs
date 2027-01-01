//! Relaxation of a rebuilt conformer (`scripts/tree_polish.py --vdw-margin 0.45 --w-rep 100`,
//! `tree_deploy.polish`): Adam on the heavy atoms with elastic restraints of every distance up to three bonds (and
//! inside a residue), and a repulsion of every heavy pair three or more bonds apart, in the same residue or not, that is
//! closer than the sum of its two van der Waals radii minus a margin. The radii and the margin are the validity check's
//! ([`crate::quality::vdw_radius`], [`crate::quality::TARGET`]), so the relaxation pushes every pair the check looks at
//! to an overlap the check accepts. The gradient is analytic, and the repelled pairs come from a neighbour list that is
//! rebuilt before any atom could have moved far enough to make a missing pair matter.

use super::meta::{PolishSettings, ShapeRelax};
use crate::error::{Error, Result};
use crate::geometry::P3;
use crate::quality::vdw_radius;
use crate::topology::Topology;

/// The restrained and the repelled pairs of a glycan's heavy atoms (indices into the heavy-atom list).
#[derive(Clone, Debug)]
pub struct RelaxPairs {
    pub n_heavy: usize,
    /// restrained pairs (i, j, weight), i < j, row-major order
    pub local: Vec<(u32, u32, f32)>,
    /// repelled pairs (i, j, floor): the floor is the radii sum minus the margin; a pair may also be restrained
    pub repel: Vec<(u32, u32, f32)>,
    /// heavy pairs four or more bonds apart in different residues: the pairs of the "severe clash" count (closer than
    /// 2.2 A), which the relaxation does not use
    pub distant: Vec<(u32, u32)>,
    /// the extra terms of the shape-preserving relaxation, when the pairs were built for it ([`RelaxPairs::with_shape`])
    pub shape: Option<ShapePairs>,
}

/// Pairs and groups of the shape-preserving relaxation (`glycoflow.tree.relax.relax_pairs` with `SHAPE_PRESERVING`).
#[derive(Clone, Debug)]
pub struct ShapePairs {
    /// ring atoms of every ring, as positions in the heavy-atom list
    pub rings: Vec<Vec<u32>>,
    /// the repelled pairs of [`RelaxPairs::repel`] (same pairs, same order) with the typed floors of the contact pairs
    pub repel: Vec<(u32, u32, f32)>,
    /// donor-involving O / N contact pairs: the pairs of the well
    pub well: Vec<(u32, u32)>,
    /// what the typed floors and the well pairs were built for (`ShapeRelax::pair_key`): a relaxation with other settings needs other pairs
    pub key: PairKey,
}

/// The settings the contact pairs of the shape-preserving relaxation depend on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairKey {
    pub floors: [Option<f32>; 5],
    pub min_sep: usize,
    pub well: bool,
}

impl ShapeRelax {
    /// The settings the pair lists of [`RelaxPairs::with_shape`] depend on.
    pub fn pair_key(&self) -> PairKey {
        PairKey {
            floors: self.floors(),
            min_sep: self.min_sep,
            well: self.well > 0.0,
        }
    }
}

impl RelaxPairs {
    pub fn new(
        topology: &Topology,
        res_ids: &[i64],
        elements: &[String],
        heavy: &[usize],
        s: &PolishSettings,
    ) -> Self {
        let n = topology.n_atoms;
        let nh = heavy.len();
        let radius: Vec<f32> = heavy
            .iter()
            .map(|&a| vdw_radius(&elements[a]) as f32)
            .collect();
        let (mut local, mut repel, mut distant) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..nh {
            for j in i + 1..nh {
                let td = topology.topo_dist[heavy[i] * n + heavy[j]];
                let same = res_ids[heavy[i]] == res_ids[heavy[j]];
                if td <= s.local_bonds || same {
                    local.push((
                        i as u32,
                        j as u32,
                        if td <= s.near_bonds {
                            s.w_near
                        } else {
                            s.w_far
                        },
                    ));
                }
                if td >= s.repel_bonds {
                    repel.push((i as u32, j as u32, radius[i] + radius[j] - s.vdw_margin));
                }
                if !same && td >= 4 {
                    distant.push((i as u32, j as u32));
                }
            }
        }
        Self {
            n_heavy: nh,
            local,
            repel,
            distant,
            shape: None,
        }
    }

    /// The pairs of the shape-preserving relaxation: typed floors for the contact pairs (heavy atoms of different residues at
    /// least four bonds and `r.min_sep` glycosidic linkages apart: C..C, C..polar, donor-donor, donor-acceptor, acceptor-acceptor),
    /// the well pairs (the donor-involving O / N pairs among them) and the rings. `relax_pairs` of `glycoflow/tree/relax.py`.
    pub fn with_shape(
        mut self,
        topology: &Topology,
        res_ids: &[i64],
        elements: &[String],
        bonds: &[[usize; 2]],
        heavy: &[usize],
        r: &ShapeRelax,
    ) -> Self {
        let n = topology.n_atoms;
        let nh = heavy.len();
        let mut has_h = vec![false; n];
        for &[a, b] in bonds {
            if elements[a] == "H" {
                has_h[b] = true;
            }
            if elements[b] == "H" {
                has_h[a] = true;
            }
        }
        let el = |i: usize| elements[heavy[i]].as_str();
        let donor: Vec<bool> = (0..nh)
            .map(|i| matches!(el(i), "O" | "N") && has_h[heavy[i]])
            .collect();
        let polar: Vec<bool> = (0..nh).map(|i| matches!(el(i), "O" | "N")).collect();
        let is_c: Vec<bool> = (0..nh).map(|i| el(i) == "C").collect();
        let sep = residue_separation(res_ids, bonds);
        let floors = r.floors();
        let mut repel = self.repel.clone();
        let mut well = Vec::new();
        // `repel` is in (i, j) row-major order: a cursor walks it together with the pairs
        let mut k = 0usize;
        for i in 0..nh {
            for j in i + 1..nh {
                let in_repel =
                    k < repel.len() && repel[k].0 as usize == i && repel[k].1 as usize == j;
                let idx = k;
                if in_repel {
                    k += 1;
                }
                let (hi, hj) = (heavy[i], heavy[j]);
                let td = topology.topo_dist[hi * n + hj];
                if td < 4 || res_ids[hi] == res_ids[hj] || sep(res_ids[hi], res_ids[hj]) < r.min_sep
                {
                    continue;
                }
                // class: CC, CP, DD, DA, AA or other; the donor-involving O / N pairs are the well's
                let (cls, in_well) = if is_c[i] && is_c[j] {
                    (Some(0), false)
                } else if (is_c[i] && polar[j]) || (polar[i] && is_c[j]) {
                    (Some(1), false)
                } else if polar[i] && polar[j] {
                    match donor[i] as u8 + donor[j] as u8 {
                        2 => (Some(2), true),
                        1 => (Some(3), true),
                        _ => (Some(4), false),
                    }
                } else {
                    (None, false)
                };
                if in_repel {
                    if let Some(f) = cls.and_then(|c| floors[c]) {
                        repel[idx].2 = f;
                    }
                }
                if in_well && r.well > 0.0 {
                    well.push((i as u32, j as u32));
                }
            }
        }
        let col: std::collections::HashMap<usize, u32> = heavy
            .iter()
            .enumerate()
            .map(|(i, &a)| (a, i as u32))
            .collect();
        let rings: Vec<Vec<u32>> = topology
            .rings
            .iter()
            .filter(|rg| rg.atoms.iter().all(|a| col.contains_key(a)))
            .map(|rg| rg.atoms.iter().map(|a| col[a]).collect())
            .collect();
        self.shape = Some(ShapePairs {
            rings,
            repel,
            well,
            key: r.pair_key(),
        });
        self
    }
}

/// Glycosidic linkages along the residue graph between two residues (0 for the same residue); `usize::MAX` for residues the graph
/// does not connect (`relax._residue_separation`). Returns a lookup by residue id.
fn residue_separation(res_ids: &[i64], bonds: &[[usize; 2]]) -> impl Fn(i64, i64) -> usize {
    let mut ids: Vec<i64> = res_ids.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let pos = |r: i64| ids.binary_search(&r).unwrap();
    let nr = ids.len();
    let mut adj: Vec<std::collections::BTreeSet<usize>> = vec![Default::default(); nr];
    for &[a, b] in bonds {
        let (ra, rb) = (pos(res_ids[a]), pos(res_ids[b]));
        if ra != rb {
            adj[ra].insert(rb);
            adj[rb].insert(ra);
        }
    }
    let mut sep = vec![usize::MAX; nr * nr];
    for s in 0..nr {
        sep[s * nr + s] = 0;
        let mut frontier = vec![s];
        while !frontier.is_empty() {
            let mut next = Vec::new();
            for &u in &frontier {
                for &v in &adj[u] {
                    if sep[s * nr + v] == usize::MAX {
                        sep[s * nr + v] = sep[s * nr + u] + 1;
                        next.push(v);
                    }
                }
            }
            frontier = next;
        }
    }
    move |a: i64, b: i64| {
        let (i, j) = (
            ids.binary_search(&a).unwrap(),
            ids.binary_search(&b).unwrap(),
        );
        sep[i * nr + j]
    }
}

#[inline]
fn dist(a: P3, b: P3) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Energy of `y` against the rest lengths `d_ref` (one per restrained pair): restraints plus repulsion.
pub fn relax_energy(p: &RelaxPairs, d_ref: &[f32], y: &[P3], s: &PolishSettings) -> f32 {
    let mut e = 0f32;
    for (&(i, j, w), &d0) in p.local.iter().zip(d_ref) {
        let d = dist(y[i as usize], y[j as usize]);
        e += w * (d - d0) * (d - d0);
    }
    let mut rep = 0f32;
    for &(i, j, floor) in &p.repel {
        let f = dist(y[i as usize], y[j as usize]);
        if f < floor {
            rep += (floor - f) * (floor - f);
        }
    }
    e + s.w_rep * rep
}

/// Rest lengths of the restrained pairs in conformer `x`.
pub fn rest_lengths(p: &RelaxPairs, x: &[P3]) -> Vec<f32> {
    p.local
        .iter()
        .map(|&(i, j, _)| dist(x[i as usize], x[j as usize]))
        .collect()
}

/// The terms of the shape-preserving relaxation beyond the legacy objective, with the settings.
struct Shape<'a> {
    pairs: &'a ShapePairs,
    cfg: &'a ShapeRelax,
}

/// Relax one conformer's heavy atoms in place with `steps` Adam steps; the distances of the input are the restraints'
/// rest lengths. Returns the number of neighbour-list builds.
pub fn relax(p: &RelaxPairs, x: &mut [P3], steps: usize, s: &PolishSettings) -> usize {
    relax_with(p, x, steps, s.lr, s.w_rep, &p.repel, None)
}

/// The shape pairs of `p` if they were built for the settings `r` (the three entry points of the shape-preserving relaxation share it).
fn shape_pairs<'a>(p: &'a RelaxPairs, r: &ShapeRelax) -> Result<&'a ShapePairs> {
    let sp = p.shape.as_ref().ok_or_else(|| {
        Error::Invalid("the pairs were not built with RelaxPairs::with_shape".into())
    })?;
    if sp.key != r.pair_key() {
        return Err(Error::Invalid(
            "the pairs were built for other contact settings (floors, min_sep, well)".into(),
        ));
    }
    if r.well > 0.0
        && !(r.well_width >= 1e-3 && r.well_width.is_finite() && r.well_centre.is_finite())
    {
        return Err(Error::Invalid(
            "the well needs a finite centre and a width of at least 1e-3".into(),
        ));
    }
    Ok(sp)
}

/// The shape-preserving relaxation of v13 (`glycoflow.tree.relax.relax` with `SHAPE_PRESERVING`): the objective of [`relax`] with
/// the typed contact floors in place of the van der Waals floors, an elastic restraint on every ring-centroid distance below
/// `cent_max` towards its value in the input, and the donor-acceptor well, for exactly `steps` steps (`r.steps` is the setting's
/// number). The pairs must come from [`RelaxPairs::with_shape`] with the same settings; otherwise this fails.
pub fn relax_shape(p: &RelaxPairs, x: &mut [P3], steps: usize, r: &ShapeRelax) -> Result<usize> {
    let sp = shape_pairs(p, r)?;
    if x.len() != p.n_heavy {
        return Err(Error::Invalid(format!(
            "relax_shape: {} heavy atoms given, {} expected",
            x.len(),
            p.n_heavy
        )));
    }
    Ok(relax_with(
        p,
        x,
        steps,
        r.lr,
        r.w_rep,
        &sp.repel,
        Some(Shape { pairs: sp, cfg: r }),
    ))
}

/// Objective of the shape-preserving relaxation at `y` against the input `x0` (rest lengths and ring-centroid distances).
pub fn relax_shape_energy(p: &RelaxPairs, x0: &[P3], y: &[P3], r: &ShapeRelax) -> Result<f32> {
    let sp = shape_pairs(p, r)?;
    let d_ref = rest_lengths(p, x0);
    let mut e = 0f32;
    for (&(i, j, w), &d0) in p.local.iter().zip(&d_ref) {
        let d = dist(y[i as usize], y[j as usize]);
        e += w * (d - d0) * (d - d0);
    }
    let mut rep = 0f32;
    for &(i, j, floor) in &sp.repel {
        let f = dist(y[i as usize], y[j as usize]);
        if f < floor {
            rep += (floor - f) * (floor - f);
        }
    }
    e += r.w_rep * rep;
    let cen = |z: &[P3], ring: &[u32]| -> [f32; 3] {
        let mut c = [0f32; 3];
        for &a in ring {
            for k in 0..3 {
                c[k] += z[a as usize][k];
            }
        }
        let n = ring.len() as f32;
        [c[0] / n, c[1] / n, c[2] / n]
    };
    let c0: Vec<[f32; 3]> = sp.rings.iter().map(|g| cen(x0, g)).collect();
    let cy: Vec<[f32; 3]> = sp.rings.iter().map(|g| cen(y, g)).collect();
    for i in 0..sp.rings.len() {
        for j in i + 1..sp.rings.len() {
            let dc0 = dist(c0[i], c0[j]);
            if dc0 < r.cent_max {
                let dc = dist(cy[i], cy[j]);
                e += r.w_cent * (dc - dc0) * (dc - dc0);
            }
        }
    }
    for &(i, j) in &sp.well {
        let d = dist(y[i as usize], y[j as usize]);
        if d < well_cutoff(r) {
            let u = (d - r.well_centre) / r.well_width;
            e -= r.well * (-0.5 * u * u).exp();
        }
    }
    Ok(e)
}

/// Gradient of the shape-preserving objective at `y` (rest lengths and ring-centroid distances of the input `x0`), every term over
/// every pair (no neighbour list): what the optimiser's analytic gradient is checked against.
pub fn relax_shape_gradient(
    p: &RelaxPairs,
    x0: &[P3],
    y: &[P3],
    r: &ShapeRelax,
) -> Result<Vec<P3>> {
    let sp = shape_pairs(p, r)?;
    let d_ref = rest_lengths(p, x0);
    let mut g = vec![[0f32; 3]; y.len()];
    let mut pair = |i: usize, j: usize, c: f32| {
        // c = dE/dd / d: the gradient of a pair term on atom i is c * (y_i - y_j), on atom j the opposite
        for k in 0..3 {
            let v = c * (y[i][k] - y[j][k]);
            g[i][k] += v;
            g[j][k] -= v;
        }
    };
    for (&(i, j, w), &d0) in p.local.iter().zip(&d_ref) {
        let d = dist(y[i as usize], y[j as usize]);
        if d > 0.0 {
            pair(i as usize, j as usize, 2.0 * w * (d - d0) / d);
        }
    }
    for &(i, j, floor) in &sp.repel {
        let d = dist(y[i as usize], y[j as usize]);
        if d < floor && d > 0.0 {
            pair(i as usize, j as usize, -2.0 * r.w_rep * (floor - d) / d);
        }
    }
    for &(i, j) in &sp.well {
        let d = dist(y[i as usize], y[j as usize]);
        if d > 0.0 && d < well_cutoff(r) {
            let u = (d - r.well_centre) / r.well_width;
            pair(
                i as usize,
                j as usize,
                r.well * (-0.5 * u * u).exp() * u / r.well_width / d,
            );
        }
    }
    if r.w_cent > 0.0 && sp.rings.len() >= 2 {
        let c0: Vec<[f32; 3]> = sp.rings.iter().map(|g| centroid(x0, g)).collect();
        let c: Vec<[f32; 3]> = sp.rings.iter().map(|g| centroid(y, g)).collect();
        for i in 0..c0.len() {
            for j in i + 1..c0.len() {
                let d0 = dist(c0[i], c0[j]);
                if d0 >= r.cent_max {
                    continue;
                }
                let diff = [c[i][0] - c[j][0], c[i][1] - c[j][1], c[i][2] - c[j][2]];
                let d = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
                if d > 0.0 {
                    let f = 2.0 * r.w_cent * (d - d0) / d;
                    for (ring, sign) in [(&sp.rings[i], 1.0f32), (&sp.rings[j], -1.0)] {
                        let share = sign * f / ring.len() as f32;
                        for &a in ring.iter() {
                            for k in 0..3 {
                                g[a as usize][k] += share * diff[k];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(g)
}

/// The well is a Gaussian: beyond its centre plus this many widths it is `exp(-72)` (about 5e-32, below anything Adam's epsilon of 1e-8
/// lets through), so pairs farther apart are left out of the neighbour list and, to give the objective one definition, out of
/// [`relax_shape_energy`] and [`relax_shape_gradient`].
const WELL_WIDTHS: f32 = 12.0;

fn well_cutoff(r: &ShapeRelax) -> f32 {
    r.well_centre + WELL_WIDTHS * r.well_width
}

fn relax_with(
    p: &RelaxPairs,
    x: &mut [P3],
    steps: usize,
    lr: f32,
    w_rep: f32,
    repel: &[(u32, u32, f32)],
    shape: Option<Shape<'_>>,
) -> usize {
    let n = p.n_heavy;
    assert_eq!(x.len(), n);
    let d_ref = rest_lengths(p, x);
    // ring-centroid restraints: the pairs of rings whose centroids are closer than `cent_max` in the input, with that distance
    let cent: Vec<(usize, usize, f32)> = match &shape {
        Some(sh) if sh.cfg.w_cent > 0.0 && sh.pairs.rings.len() >= 2 => {
            let c0: Vec<[f32; 3]> = sh.pairs.rings.iter().map(|g| centroid(x, g)).collect();
            let mut v = Vec::new();
            for i in 0..c0.len() {
                for j in i + 1..c0.len() {
                    let d = dist(c0[i], c0[j]);
                    if d < sh.cfg.cent_max {
                        v.push((i, j, d));
                    }
                }
            }
            v
        }
        _ => Vec::new(),
    };
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f32);
    // a pair outside the list at a build is at least `skin` beyond its floor; no atom has moved by half of that since
    let skin = 1.5f32;
    let mut m = vec![[0f32; 3]; n];
    let mut v = vec![[0f32; 3]; n];
    let mut grad = vec![[0f32; 3]; n];
    let mut list: Vec<(u32, u32, f32)> = Vec::new();
    let mut well_list: Vec<(u32, u32)> = Vec::new();
    let mut built_at = x.to_vec();
    let mut builds = 0;
    let mut stale = true;
    for t in 1..=steps {
        if !stale {
            let lim = (skin * 0.5) * (skin * 0.5);
            stale = x.iter().zip(&built_at).any(|(a, b)| {
                let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > lim
            });
        }
        if stale {
            list.clear();
            list.extend(
                repel
                    .iter()
                    .copied()
                    .filter(|&(i, j, floor)| dist(x[i as usize], x[j as usize]) < floor + skin),
            );
            if let Some(sh) = &shape {
                well_list.clear();
                well_list.extend(sh.pairs.well.iter().copied().filter(|&(i, j)| {
                    dist(x[i as usize], x[j as usize]) < well_cutoff(sh.cfg) + skin
                }));
            }
            built_at.copy_from_slice(x);
            builds += 1;
            stale = false;
        }
        for g in grad.iter_mut() {
            *g = [0.0; 3];
        }
        for (&(i, j, w), &d0) in p.local.iter().zip(&d_ref) {
            let (i, j) = (i as usize, j as usize);
            let diff = [x[i][0] - x[j][0], x[i][1] - x[j][1], x[i][2] - x[j][2]];
            let d = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
            if d > 0.0 {
                let c = 2.0 * w * (d - d0) / d;
                for k in 0..3 {
                    grad[i][k] += c * diff[k];
                    grad[j][k] -= c * diff[k];
                }
            }
        }
        for &(i, j, floor) in &list {
            let (i, j) = (i as usize, j as usize);
            let diff = [x[i][0] - x[j][0], x[i][1] - x[j][1], x[i][2] - x[j][2]];
            let d = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
            if d < floor && d > 0.0 {
                let c = -2.0 * w_rep * (floor - d) / d;
                for k in 0..3 {
                    grad[i][k] += c * diff[k];
                    grad[j][k] -= c * diff[k];
                }
            }
        }
        if let Some(sh) = &shape {
            // ring centroids: E = w_cent * sum (|c_i - c_j| - d0)^2, each centroid the mean of its ring's atoms
            if !cent.is_empty() {
                let c: Vec<[f32; 3]> = sh.pairs.rings.iter().map(|g| centroid(x, g)).collect();
                for &(i, j, d0) in &cent {
                    let diff = [c[i][0] - c[j][0], c[i][1] - c[j][1], c[i][2] - c[j][2]];
                    let d = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
                    if d > 0.0 {
                        let f = 2.0 * sh.cfg.w_cent * (d - d0) / d;
                        for (ring, sign) in
                            [(&sh.pairs.rings[i], 1.0f32), (&sh.pairs.rings[j], -1.0)]
                        {
                            let share = sign * f / ring.len() as f32;
                            for &a in ring {
                                for k in 0..3 {
                                    grad[a as usize][k] += share * diff[k];
                                }
                            }
                        }
                    }
                }
            }
            // the well: E = -depth * exp(-0.5 ((r - centre) / width)^2)
            if sh.cfg.well > 0.0 {
                for &(i, j) in &well_list {
                    let (i, j) = (i as usize, j as usize);
                    let diff = [x[i][0] - x[j][0], x[i][1] - x[j][1], x[i][2] - x[j][2]];
                    let d = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
                    if d > 0.0 && d < well_cutoff(sh.cfg) {
                        let u = (d - sh.cfg.well_centre) / sh.cfg.well_width;
                        let c = sh.cfg.well * (-0.5 * u * u).exp() * u / sh.cfg.well_width / d;
                        for k in 0..3 {
                            grad[i][k] += c * diff[k];
                            grad[j][k] -= c * diff[k];
                        }
                    }
                }
            }
        }
        // torch.optim.Adam (lr, betas (0.9, 0.999), eps 1e-8, no weight decay)
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        let step_size = (lr as f64 / bc1) as f32;
        let bc2_sqrt = bc2.sqrt() as f32;
        for a in 0..n {
            for k in 0..3 {
                let g = grad[a][k];
                m[a][k] += (g - m[a][k]) * (1.0 - b1 as f32);
                v[a][k] = v[a][k] * b2 as f32 + (1.0 - b2 as f32) * g * g;
                let denom = v[a][k].sqrt() / bc2_sqrt + eps;
                x[a][k] -= step_size * m[a][k] / denom;
            }
        }
    }
    builds
}

fn centroid(x: &[P3], ring: &[u32]) -> [f32; 3] {
    let mut c = [0f32; 3];
    for &a in ring {
        for k in 0..3 {
            c[k] += x[a as usize][k];
        }
    }
    let n = ring.len() as f32;
    [c[0] / n, c[1] / n, c[2] / n]
}
