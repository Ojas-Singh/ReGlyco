//! From χ angles to atoms: the rigid-group construction of AlphaFold 2, as
//! LigandMPNN's packer uses it. Each residue's atoms sit in up to eight
//! rigid groups (backbone, three backbone torsions, χ1 to χ4), each a fixed
//! frame turned about its x axis by its torsion.

use crate::model::P3;
use crate::tensors::{Tensors, WeightsError};

type M3 = [[f32; 3]; 3];

#[derive(Debug, Clone, Copy)]
struct Rigid {
    rotation: M3,
    translation: P3,
}

fn mat_mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn mat_vec(a: &M3, v: P3) -> P3 {
    std::array::from_fn(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}

impl Rigid {
    fn compose(&self, other: &Rigid) -> Rigid {
        let moved = mat_vec(&self.rotation, other.translation);
        Rigid {
            rotation: mat_mul(&self.rotation, &other.rotation),
            translation: [
                moved[0] + self.translation[0],
                moved[1] + self.translation[1],
                moved[2] + self.translation[2],
            ],
        }
    }

    fn apply(&self, v: P3) -> P3 {
        let moved = mat_vec(&self.rotation, v);
        [
            moved[0] + self.translation[0],
            moved[1] + self.translation[1],
            moved[2] + self.translation[2],
        ]
    }

    fn invert_apply(&self, v: P3) -> P3 {
        let d = [
            v[0] - self.translation[0],
            v[1] - self.translation[1],
            v[2] - self.translation[2],
        ];
        std::array::from_fn(|i| {
            self.rotation[0][i] * d[0] + self.rotation[1][i] * d[1] + self.rotation[2][i] * d[2]
        })
    }

    /// The backbone frame of a residue from its N, CA and C: CA at the
    /// origin, C on the x axis, N in the xy plane.
    fn backbone(n: P3, ca: P3, c: P3) -> Rigid {
        const EPS: f32 = 1.0e-9;
        let n = [n[0] - ca[0], n[1] - ca[1], n[2] - ca[2]];
        let c = [c[0] - ca[0], c[1] - ca[1], c[2] - ca[2]];
        let norm = (EPS + c[0] * c[0] + c[1] * c[1]).sqrt();
        let (sin_c1, cos_c1) = (-c[1] / norm, c[0] / norm);
        let c1: M3 = [
            [cos_c1, -sin_c1, 0.0],
            [sin_c1, cos_c1, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let norm = (EPS + c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        let (sin_c2, cos_c2) = (c[2] / norm, (c[0] * c[0] + c[1] * c[1]).sqrt() / norm);
        let c2: M3 = [
            [cos_c2, 0.0, sin_c2],
            [0.0, 1.0, 0.0],
            [-sin_c2, 0.0, cos_c2],
        ];
        let c_rotation = mat_mul(&c2, &c1);
        let n = mat_vec(&c_rotation, n);
        let norm = (EPS + n[1] * n[1] + n[2] * n[2]).sqrt();
        let (sin_n, cos_n) = (-n[2] / norm, n[1] / norm);
        let n_rotation: M3 = [[1.0, 0.0, 0.0], [0.0, cos_n, -sin_n], [0.0, sin_n, cos_n]];
        let rotation = mat_mul(&n_rotation, &c_rotation);
        // The transpose takes the reference backbone to the input.
        Rigid {
            rotation: std::array::from_fn(|i| std::array::from_fn(|j| rotation[j][i])),
            translation: ca,
        }
    }
}

/// The residue tables of the construction.
pub struct Builder {
    /// `[type][group]`: the default frame of each rigid group.
    default_frames: Vec<[Rigid; 8]>,
    /// `[type][atom14 slot]`: the group of the atom, its position in the group, whether the type has it.
    group: Vec<[usize; 14]>,
    position: Vec<[P3; 14]>,
    exists: Vec<[bool; 14]>,
    /// From the packer's residue alphabet to the tables' order.
    order: Vec<usize>,
}

impl Builder {
    pub fn load(tensors: &Tensors) -> Result<Self, WeightsError> {
        let frames = tensors.floats("table.rigid_group_default_frame", &[21, 8, 4, 4])?;
        let positions = tensors.floats("table.atom14_rigid_group_positions", &[21, 14, 3])?;
        let mask = tensors.floats("table.atom14_mask", &[21, 14])?;
        let (_, groups) = tensors.integers("table.atom14_to_rigid_group")?;
        let (_, order) = tensors.integers("table.mpnn_to_af2")?;
        Ok(Self {
            default_frames: (0..21)
                .map(|t| {
                    std::array::from_fn(|g| {
                        let m = &frames[(t * 8 + g) * 16..(t * 8 + g + 1) * 16];
                        Rigid {
                            rotation: std::array::from_fn(|i| {
                                std::array::from_fn(|j| m[i * 4 + j])
                            }),
                            translation: [m[3], m[7], m[11]],
                        }
                    })
                })
                .collect(),
            group: (0..21)
                .map(|t| std::array::from_fn(|a| groups[t * 14 + a] as usize))
                .collect(),
            position: (0..21)
                .map(|t| {
                    std::array::from_fn(|a| {
                        std::array::from_fn(|x| positions[(t * 14 + a) * 3 + x])
                    })
                })
                .collect(),
            exists: (0..21)
                .map(|t| std::array::from_fn(|a| mask[t * 14 + a] > 0.0))
                .collect(),
            order: order.iter().map(|v| *v as usize).collect(),
        })
    }

    /// Which atom14 slots a residue type has.
    pub fn exists(&self, residue_type: usize) -> [bool; 14] {
        self.exists[self.order[residue_type]]
    }

    /// How many χ angles a residue type has.
    pub fn chi_count(&self, residue_type: usize) -> usize {
        let t = self.order[residue_type];
        (0..14)
            .filter(|a| self.exists[t][*a])
            .map(|a| self.group[t][a])
            .max()
            .map_or(0, |g| g.saturating_sub(3))
    }

    /// The atoms of one residue in atom14 order (N, CA, C, O, CB, then the
    /// side chain) from its backbone and χ angles. Slots the type lacks are
    /// at the origin. The backbone atoms are the ideal ones of the frame.
    pub fn atoms(&self, residue_type: usize, backbone: &[P3; 4], chi: [f32; 4]) -> [P3; 14] {
        let t = self.order[residue_type];
        let frame = Rigid::backbone(backbone[0], backbone[1], backbone[2]);
        let turn = |angle: f32| -> Rigid {
            let (s, c) = angle.sin_cos();
            Rigid {
                rotation: [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
                translation: [0.0; 3],
            }
        };
        let defaults = &self.default_frames[t];
        // ψ places the carbonyl oxygen: the turn of its group that puts the ideal O where the input has it.
        let psi_default = frame.compose(&defaults[3]);
        let seen = psi_default.invert_apply(backbone[3]);
        let ideal = self.position[t][3];
        let psi = seen[2].atan2(seen[1]) - ideal[2].atan2(ideal[1]);
        let mut to_backbone = [defaults[0]; 8];
        to_backbone[3] = defaults[3].compose(&turn(psi));
        to_backbone[4] = defaults[4].compose(&turn(chi[0]));
        for g in 5..8 {
            to_backbone[g] = to_backbone[g - 1].compose(&defaults[g].compose(&turn(chi[g - 4])));
        }
        std::array::from_fn(|a| {
            if self.exists[t][a] {
                frame
                    .compose(&to_backbone[self.group[t][a]])
                    .apply(self.position[t][a])
            } else {
                [0.0; 3]
            }
        })
    }
}
