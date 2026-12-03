//! Internal coordinates of a conformer: slot values from coordinates (`tree.slot_values`), coordinates from slot values
//! (`tree.rebuild`), bridge angles (`geometry.bond_angle` / `set_angles`) and the pair features of the placed sugars
//! (`tree.geo_features`).

use super::meta::{Rbf, TreeConstants};
use super::tables::{TreeTables, KIND_ANGLE, KIND_PUCK, KIND_TORS};
use crate::geometry::{dihedrals, set_torsions, P3};
use crate::pucker::{ring_pucker, set_puckers, Ring};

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
/// `F.normalize(v, eps=eps)`: `v / max(|v|, eps)`
#[inline]
fn normalize(v: P3, eps: f32) -> P3 {
    let n = dot(v, v).sqrt().max(eps);
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Bond angle a-b-c in radians (`geometry.bond_angle`).
pub fn bond_angle(a: P3, b: P3, c: P3) -> f32 {
    let u = normalize(sub(a, b), 1e-8);
    let v = normalize(sub(c, b), 1e-8);
    dot(u, v).clamp(-1.0 + 1e-7, 1.0 - 1e-7).acos()
}

/// Open every bridge angle to `target[s]` (radians) by turning the distal side of its linkage about the normal of the
/// a-b-c plane (`geometry.set_angles`): the deltas are measured first, the rotations applied in sugar order.
pub fn set_angles(x: &mut [P3], t: &TreeTables, target: &[f32]) {
    let delta: Vec<f32> = (0..t.n_sugars)
        .map(|s| {
            if t.has_ang[s] {
                let [a, b, c] = t.ang_tri[s];
                target[s] - bond_angle(x[a], x[b], x[c])
            } else {
                0.0
            }
        })
        .collect();
    for s in 0..t.n_sugars {
        if !t.has_ang[s] {
            continue;
        }
        let [a, b, c] = t.ang_tri[s];
        let (pa, pb, pc) = (x[a], x[b], x[c]);
        let u = normalize(cross(sub(pa, pb), sub(pc, pb)), 1e-8);
        let (sin, cos) = (delta[s].sin(), delta[s].cos());
        let omc = 1.0 - cos;
        for &i in &t.hdistal[t.ang_tor[s]] {
            let v = sub(x[i], pb);
            let cr = cross(u, v);
            let d = dot(u, v);
            let mut out = [0f32; 3];
            for k in 0..3 {
                out[k] = pb[k] + ((v[k] * cos + cr[k] * sin) + u[k] * d * omc);
            }
            x[i] = out;
        }
    }
}

/// Slot values [R*V] of a conformer: torsions in radians, the bridge angle and the pucker components in standard units.
pub fn slot_values(t: &TreeTables, c: &TreeConstants, x: &[P3]) -> Vec<f32> {
    let tors = dihedrals(x, &t.hquads);
    let x64: Vec<[f64; 3]> = x
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let nv = t.n_slots;
    let mut out = vec![0f32; t.n_sugars * nv];
    for s in 0..t.n_sugars {
        let ang = if t.has_ang[s] {
            let [a, b, cc] = t.ang_tri[s];
            (bond_angle(x[a], x[b], x[cc]) - c.angle_mean) / c.angle_scale
        } else {
            0.0
        };
        let p = ring_pucker(&x64, &t.rings[s]);
        for v in 0..nv {
            let i = s * nv + v;
            out[i] = match t.slot_kind[i] {
                KIND_TORS => tors[t.slot_ref[i]],
                KIND_PUCK => p[t.slot_ref[i].min(2)] as f32 / c.pucker_scale,
                KIND_ANGLE => ang,
                _ => 0.0,
            };
        }
    }
    out
}

/// The rigid `template` with the slot values `vals` [R*V] (`tree.rebuild`): every ring takes its pucker, every bridge its
/// angle, then every torsion its value.
pub fn rebuild(t: &TreeTables, c: &TreeConstants, template: &[P3], vals: &[f32]) -> Vec<P3> {
    let nv = t.n_slots;
    let targets: Vec<[f64; 3]> = (0..t.n_sugars)
        .map(|s| {
            let mut q = [0f64; 3];
            for (comp, qc) in q.iter_mut().enumerate() {
                let i = s * nv + comp;
                if t.slot_kind[i] == KIND_PUCK {
                    *qc = (vals[i] * c.pucker_scale) as f64;
                }
            }
            q
        })
        .collect();
    let mut xd: Vec<[f64; 3]> = template
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    set_puckers(&mut xd, &t.rings, &targets);
    let mut x: Vec<P3> = xd
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let tau: Vec<f32> = (0..t.n_sugars)
        .map(|s| {
            if t.has_ang[s] {
                vals[s * nv + t.ang_slot[s]] * c.angle_scale + c.angle_mean
            } else {
                0.0
            }
        })
        .collect();
    set_angles(&mut x, t, &tau);
    let mut target = vec![0f32; t.n_torsions()];
    for s in 0..t.n_sugars {
        for v in 0..nv {
            let i = s * nv + v;
            if t.slot_kind[i] == KIND_TORS {
                target[t.slot_ref[i]] = vals[i];
            }
        }
    }
    set_torsions(&mut x, &t.hquads, &t.hdistal, &target);
    x
}

/// Local frame of a sugar's ring and the atoms it is built from.
#[derive(Clone, Copy, Debug)]
pub struct RingFrame {
    pub cen: P3,
    /// columns e1, e2, e3 of the frame
    pub e: [P3; 3],
    pub atoms: [P3; 6],
    pub n: usize,
}

pub fn ring_frame(x: &[P3], ring: &Ring) -> RingFrame {
    let n = ring.atoms.len().min(6);
    let mut atoms = [[0f32; 3]; 6];
    for (k, &a) in ring.atoms.iter().take(6).enumerate() {
        atoms[k] = x[a];
    }
    let mut s = [0f32; 3];
    for p in atoms.iter().take(n) {
        for k in 0..3 {
            s[k] += p[k];
        }
    }
    let cnt = n.max(1) as f32;
    let cen = [s[0] / cnt, s[1] / cnt, s[2] / cnt];
    let e1 = normalize(sub(atoms[1], cen), 1e-6);
    let e3 = normalize(cross(e1, sub(atoms[3], cen)), 1e-6);
    let e2 = cross(e3, e1);
    RingFrame {
        cen,
        e: [e1, e2, e3],
        atoms,
        n,
    }
}

/// `torch.linspace(0, max, bins)` in float32.
pub fn linspace(max: f32, bins: usize) -> Vec<f32> {
    if bins == 1 {
        return vec![0.0];
    }
    let step = max / (bins - 1) as f32;
    let half = bins / 2;
    (0..bins)
        .map(|i| {
            if i < half {
                step * i as f32
            } else {
                max - step * (bins - 1 - i) as f32
            }
        })
        .collect()
}

/// Radial basis of a distance written to `out[bins]` (`model.rbf`).
pub fn rbf(d: f32, rbf: &Rbf, centers: &[f32], out: &mut [f32]) {
    let width = rbf.max / rbf.bins as f32;
    for (o, c) in out.iter_mut().zip(centers) {
        let z = (d - c) / width;
        *o = (-(z * z)).exp();
    }
}

/// Features of sugar `j` seen from the ring frame of sugar `i` (`tree.geo_features`, one pair): the position of j in
/// i's frame, the rotation between the two frames and the closest approach of their ring atoms.
pub fn geo_pair(
    fi: &RingFrame,
    fj: &RingFrame,
    cd: &Rbf,
    cd_centers: &[f32],
    cm: &Rbf,
    cm_centers: &[f32],
    out: &mut [f32],
) {
    let d = sub(fj.cen, fi.cen);
    let rel = [dot(fi.e[0], d), dot(fi.e[1], d), dot(fi.e[2], d)];
    let dist = dot(rel, rel).sqrt();
    let nb = cd.bins;
    rbf(dist, cd, cd_centers, &mut out[..nb]);
    let inv = 1.0 / dist.max(1e-3);
    for k in 0..3 {
        out[nb + k] = rel[k] * inv;
    }
    for l in 0..3 {
        for m in 0..3 {
            out[nb + 3 + 3 * l + m] = dot(fi.e[l], fj.e[m]);
        }
    }
    let mut dmin = 99.0f32;
    for a in 0..fi.n {
        for b in 0..fj.n {
            let v = sub(fi.atoms[a], fj.atoms[b]);
            dmin = dmin.min(dot(v, v).sqrt());
        }
    }
    rbf(dmin, cm, cm_centers, &mut out[nb + 12..nb + 12 + cm.bins]);
}

/// All pair features [R*R*geo_dim] of a conformer (the sugar-pair matrix of `tree.geo_features`).
pub fn geo_features(t: &TreeTables, c: &TreeConstants, x: &[P3]) -> Vec<f32> {
    let r = t.n_sugars;
    let g = c.geo_dim;
    let frames: Vec<RingFrame> = t.rings.iter().map(|ring| ring_frame(x, ring)).collect();
    let (cdc, cmc) = (
        linspace(c.rbf_dist.max, c.rbf_dist.bins),
        linspace(c.rbf_dmin.max, c.rbf_dmin.bins),
    );
    let mut out = vec![0f32; r * r * g];
    for i in 0..r {
        for j in 0..r {
            geo_pair(
                &frames[i],
                &frames[j],
                &c.rbf_dist,
                &cdc,
                &c.rbf_dmin,
                &cmc,
                &mut out[(i * r + j) * g..(i * r + j + 1) * g],
            );
        }
    }
    out
}
