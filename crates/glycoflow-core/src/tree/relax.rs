//! Relaxation of a rebuilt conformer (`scripts/tree_polish.py --vdw-margin 0.45 --w-rep 100`,
//! `tree_deploy.polish`): Adam on the heavy atoms with elastic restraints of every distance up to three bonds (and
//! inside a residue), and a repulsion of every heavy pair three or more bonds apart, in the same residue or not, that is
//! closer than the sum of its two van der Waals radii minus a margin. The radii and the margin are the validity check's
//! ([`crate::quality::vdw_radius`], [`crate::quality::TARGET`]), so the relaxation pushes every pair the check looks at
//! to an overlap the check accepts. The gradient is analytic, and the repelled pairs come from a neighbour list that is
//! rebuilt before any atom could have moved far enough to make a missing pair matter.

use super::meta::PolishSettings;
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
        }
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

/// Relax one conformer's heavy atoms in place with `steps` Adam steps; the distances of the input are the restraints'
/// rest lengths. Returns the number of neighbour-list builds.
pub fn relax(p: &RelaxPairs, x: &mut [P3], steps: usize, s: &PolishSettings) -> usize {
    let n = p.n_heavy;
    assert_eq!(x.len(), n);
    let d_ref = rest_lengths(p, x);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f32);
    // a pair outside the list at a build is at least `skin` beyond its floor; no atom has moved by half of that since
    let skin = 1.5f32;
    let mut m = vec![[0f32; 3]; n];
    let mut v = vec![[0f32; 3]; n];
    let mut grad = vec![[0f32; 3]; n];
    let mut list: Vec<(u32, u32, f32)> = Vec::new();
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
                p.repel
                    .iter()
                    .copied()
                    .filter(|&(i, j, floor)| dist(x[i as usize], x[j as usize]) < floor + skin),
            );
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
                let c = -2.0 * s.w_rep * (floor - d) / d;
                for k in 0..3 {
                    grad[i][k] += c * diff[k];
                    grad[j][k] -= c * diff[k];
                }
            }
        }
        // torch.optim.Adam (lr, betas (0.9, 0.999), eps 1e-8, no weight decay)
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        let step_size = (s.lr as f64 / bc1) as f32;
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
