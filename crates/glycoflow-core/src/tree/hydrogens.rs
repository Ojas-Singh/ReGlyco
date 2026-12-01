//! Polar hydrogens put back after a relaxation: each keeps, from its parent atom, the bond length, the angle to the
//! parent's first heavy neighbour and the torsion about that bond that it has in the unrelaxed conformer
//! (`tree_deploy.place_hydrogens`), so no X-H bond changes length.

use crate::geometry::{dihedral, P3};

/// (hydrogen, parent, q, r): q the lowest-index heavy neighbour of the parent, r the lowest-index heavy neighbour of q
/// other than the parent (`usize::MAX` when there is none).
pub type HFrame = [usize; 4];

pub fn hydrogen_frames(elements: &[String], bonds: &[[usize; 2]]) -> Vec<HFrame> {
    let n = elements.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[a, b] in bonds {
        adj[a].push(b);
        adj[b].push(a);
    }
    let heavy = |a: usize| elements[a] != "H";
    let mut out = Vec::new();
    for h in 0..n {
        if heavy(h) {
            continue;
        }
        let Some(&p) = adj[h].iter().find(|&&a| heavy(a)) else {
            continue;
        };
        let mut qs: Vec<usize> = adj[p].iter().copied().filter(|&a| heavy(a)).collect();
        qs.sort_unstable();
        let Some(&q) = qs.first() else { continue };
        let mut rs: Vec<usize> = adj[q]
            .iter()
            .copied()
            .filter(|&a| heavy(a) && a != p)
            .collect();
        rs.sort_unstable();
        out.push([h, p, q, rs.first().copied().unwrap_or(usize::MAX)]);
    }
    out
}

#[inline]
fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot(a: P3, b: P3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn unit(v: P3) -> P3 {
    let n = dot(v, v).sqrt().max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

/// The atom d with |c-d| = bond, cos(angle b-c-d) = cos_t and torsion a-b-c-d = phi (`tree_deploy.nerf`).
pub fn nerf(a: P3, b: P3, c: P3, bond: f32, cos_t: f32, phi: f32) -> P3 {
    let bc = unit(sub(c, b));
    let n = unit(cross(sub(b, a), bc));
    let m = cross(n, bc);
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let (cp, sp) = (phi.cos(), phi.sin());
    let mut d = [0f32; 3];
    for k in 0..3 {
        d[k] = c[k] + bond * (-cos_t * bc[k] + (sin_t * cp) * m[k] + (sin_t * sp) * n[k]);
    }
    d
}

/// `y` with every hydrogen of `frames` re-placed from the heavy atoms of `y` using the internal coordinates it has in
/// `x_ref`. `y` holds all atoms (the hydrogens' own entries are overwritten).
pub fn place_hydrogens(x_ref: &[P3], y: &mut [P3], frames: &[HFrame]) {
    for &[h, p, q, r] in frames {
        let (xh, xp, xq) = (x_ref[h], x_ref[p], x_ref[q]);
        let d = sub(xh, xp);
        let bond = dot(d, d).sqrt();
        let (u, w) = (unit(sub(xh, xp)), unit(sub(xq, xp)));
        let cos_t = dot(u, w).clamp(-1.0, 1.0);
        let (a, phi) = if r != usize::MAX {
            (y[r], dihedral(x_ref[h], x_ref[p], x_ref[q], x_ref[r]))
        } else {
            // no heavy atom beyond q to define a torsion: any fixed direction perpendicular to q-p
            let axis = unit(sub(y[p], y[q]));
            let mut helper = [0f32; 3];
            let k = (0..3)
                .min_by(|&i, &j| axis[i].abs().partial_cmp(&axis[j].abs()).unwrap())
                .unwrap();
            helper[k] = 1.0;
            let perp = unit(cross(axis, helper));
            (
                [y[q][0] + perp[0], y[q][1] + perp[1], y[q][2] + perp[2]],
                0.0,
            )
        };
        y[h] = nerf(a, y[q], y[p], bond, cos_t, phi);
    }
}
