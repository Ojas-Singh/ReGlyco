//! Internal coordinates in ångströms and radians, on plain `[f64; 3]`.

pub type V3 = [f64; 3];

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: V3, factor: f64) -> V3 {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

pub fn distance(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}

pub fn unit(a: V3) -> V3 {
    scale(a, 1.0 / norm(a).max(1e-12))
}

/// Angle at `b`.
pub fn angle(a: V3, b: V3, c: V3) -> f64 {
    let (u, v) = (unit(sub(a, b)), unit(sub(c, b)));
    norm(cross(u, v)).atan2(dot(u, v))
}

/// Signed torsion a–b–c–d in (−π, π].
pub fn dihedral(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let axis = unit(sub(c, b));
    let (u, v) = (sub(a, b), sub(d, c));
    let u = sub(u, scale(axis, dot(u, axis)));
    let v = sub(v, scale(axis, dot(v, axis)));
    dot(cross(axis, u), v).atan2(dot(u, v))
}

/// Place d from the bond c–d, the angle b–c–d and the signed torsion a–b–c–d.
pub fn extend(a: V3, b: V3, c: V3, length: f64, theta: f64, torsion: f64) -> V3 {
    let axis = unit(sub(c, b));
    let normal = unit(cross(sub(b, a), axis));
    let tangent = cross(normal, axis);
    let direction = add(
        scale(axis, -theta.cos()),
        scale(
            add(scale(tangent, torsion.cos()), scale(normal, torsion.sin())),
            theta.sin(),
        ),
    );
    add(c, scale(direction, length))
}

/// Rows along b→c, toward a in the a–b–c plane, and their cross product.
pub fn frame3(a: V3, b: V3, c: V3) -> [V3; 3] {
    let x = unit(sub(c, b));
    let z = unit(cross(x, sub(a, b)));
    [x, cross(z, x), z]
}

/// Row vector times a matrix given by its rows: `Σ v[i] · rows[i]`.
pub fn row_times(v: V3, rows: &[V3; 3]) -> V3 {
    add(
        add(scale(rows[0], v[0]), scale(rows[1], v[1])),
        scale(rows[2], v[2]),
    )
}

/// The difference of two angles, wrapped to (−π, π].
pub fn wrap(angle: f64) -> f64 {
    angle.sin().atan2(angle.cos())
}

/// Unit normal of the best plane through `points` (the direction of least
/// variance). Its sign is arbitrary.
// Jacobi rotations are written on matrix indices.
#[allow(clippy::needless_range_loop)]
pub fn plane_normal(points: &[V3]) -> V3 {
    let n = points.len() as f64;
    let centre = scale(points.iter().fold([0.0; 3], |sum, p| add(sum, *p)), 1.0 / n);
    let mut m = [[0.0f64; 3]; 3];
    for p in points {
        let d = sub(*p, centre);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    // The eigenvector of the smallest eigenvalue of the covariance, by
    // Jacobi rotations (a 3 × 3 symmetric matrix converges in a few sweeps).
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let (mut p, mut q, mut largest) = (0, 1, 0.0f64);
        for i in 0..3 {
            for j in (i + 1)..3 {
                if m[i][j].abs() > largest {
                    largest = m[i][j].abs();
                    (p, q) = (i, j);
                }
            }
        }
        if largest < 1e-15 {
            break;
        }
        let theta = 0.5 * (2.0 * m[p][q]).atan2(m[q][q] - m[p][p]);
        let (c, s) = (theta.cos(), theta.sin());
        for k in 0..3 {
            let (mkp, mkq) = (m[k][p], m[k][q]);
            m[k][p] = c * mkp - s * mkq;
            m[k][q] = s * mkp + c * mkq;
        }
        for k in 0..3 {
            let (mpk, mqk) = (m[p][k], m[q][k]);
            m[p][k] = c * mpk - s * mqk;
            m[q][k] = s * mpk + c * mqk;
        }
        for row in &mut v {
            let (vp, vq) = (row[p], row[q]);
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let smallest = (0..3)
        .min_by(|a, b| m[*a][*a].total_cmp(&m[*b][*b]))
        .expect("three eigenvalues");
    unit([v[0][smallest], v[1][smallest], v[2][smallest]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_reproduces_its_internal_coordinates() {
        let (a, b, c) = ([0.3, 1.2, -0.4], [1.1, 0.2, 0.0], [2.4, 0.5, 0.6]);
        let d = extend(a, b, c, 1.45, 2.0, -1.1);
        assert!((distance(c, d) - 1.45).abs() < 1e-12);
        assert!((angle(b, c, d) - 2.0).abs() < 1e-12);
        assert!((dihedral(a, b, c, d) + 1.1).abs() < 1e-12);
    }

    #[test]
    fn the_normal_of_a_tilted_ring_is_found() {
        let normal = unit([0.2, -0.5, 0.8]);
        let x = unit(cross(normal, [1.0, 0.0, 0.0]));
        let y = cross(normal, x);
        let ring = (0..6)
            .map(|k| {
                let t = std::f64::consts::PI / 3.0 * k as f64;
                add(
                    [4.0, 1.0, -2.0],
                    add(scale(x, 1.4 * t.cos()), scale(y, 1.4 * t.sin())),
                )
            })
            .collect::<Vec<_>>();
        assert!((dot(plane_normal(&ring), normal).abs() - 1.0).abs() < 1e-10);
    }
}
