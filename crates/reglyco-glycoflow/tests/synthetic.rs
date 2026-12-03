//! Offline check of the objective and its analytic gradients on a synthetic site: a small
//! protein-like environment, a density box built from a known glycan pose, a marginal prior from
//! synthetic samples. Gradients with respect to torsions and both attachment angles are compared
//! with central finite differences of the total objective. Needs only the residue library of the
//! licensed GlycoFlow model directory (`GLYCOFLOW_MODEL`; no weights, map or network are used);
//! run with `--ignored`.

use std::path::Path;

use glycoflow_core::rng::SplitMix64;
use reglyco_density::site_likelihood::{
    SiteBox, SiteEnvironmentAtom, SiteLikelihood, SiteLikelihoodOptions, splat,
};
use reglyco_glycoflow::observation::DensityObservation;
use reglyco_glycoflow::prior::MarginalPrior;
use reglyco_glycoflow::problem::{Pose, ProblemOptions, SiteProblem, build_glycan};
use reglyco_glycoflow::search::{EarlyStop, refine};
use reglyco_glycoflow::site::{SequenceProvenance, Site, SymmetryInfo};
use reglyco_glycoflow::symmetry::EnvAtom;

const SEQUENCE: &str = "DManpb1-4DGlcpNAcb1-4DGlcpNAcb1-OH";
const NEEDS_MODEL: &str =
    "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)";

fn library() -> glycoflow_core::ResidueLibrary {
    let path = Path::new(&std::env::var("GLYCOFLOW_MODEL").expect(NEEDS_MODEL))
        .join("residue_library.json");
    glycoflow_core::ResidueLibrary::from_json_slice(
        &std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

fn atom(name: &str, residue: i32, z: f64, p: [f64; 3]) -> EnvAtom {
    EnvAtom {
        position: p,
        atomic_number: z,
        chain: "A".into(),
        residue_number: residue,
        residue_name: if residue == 10 {
            "ASN".into()
        } else {
            "ALA".into()
        },
        atom_name: name.into(),
        op: 0,
        shift: [0, 0, 0],
    }
}

fn site() -> Site {
    // Asn side chain ending at ND2 (origin), and a slab of "protein" atoms below the site
    let anchor = [[-1.0, -2.3, 0.4], [-0.6, -1.1, -0.1], [0.0, 0.0, 0.0]];
    let mut env = vec![
        atom("CA", 10, 6.0, [-2.3, -2.6, 0.2]),
        atom("CB", 10, 6.0, anchor[0]),
        atom("CG", 10, 6.0, anchor[1]),
        atom("OD1", 10, 8.0, [-0.8, -0.9, -1.3]),
        atom("ND2", 10, 7.0, anchor[2]),
    ];
    let mut rng = SplitMix64::new(7);
    for k in 0..160 {
        let p = [
            rng.uniform_f64() * 24.0 - 12.0,
            -4.5 - rng.uniform_f64() * 6.0,
            rng.uniform_f64() * 24.0 - 12.0,
        ];
        let (name, z) = if k % 3 == 0 { ("O", 8.0) } else { ("C", 6.0) };
        env.push(atom(name, 20 + k, z, p));
    }
    Site {
        residue: glysys::ResidueId {
            chain: "A".into(),
            number: 10,
            insertion_code: None,
        },
        residue_name: "ASN".into(),
        anchor_names: ["CB".into(), "CG".into(), "ND2".into()],
        anchor,
        deposited: None,
        sequence: SequenceProvenance {
            sequence: SEQUENCE.into(),
            source: "requested".into(),
            crabwurcs_glycam: None,
            deposited_tree_glycam: None,
            warnings: Vec::new(),
        },
        environment: env,
        symmetry: SymmetryInfo {
            applied: false,
            space_group: None,
            space_group_number: None,
            operators: 1,
            cell: None,
            reason: "synthetic".into(),
        },
    }
}

fn problem(site: &Site, observed: Option<SiteBox>) -> SiteProblem {
    let glycan = build_glycan(&library(), SEQUENCE, 4, 0).unwrap();
    let options = SiteLikelihoodOptions {
        sigma_angstrom: 0.9,
        spacing_angstrom: 0.5,
        radius_angstrom: 14.0,
        resolution_angstrom: 2.5,
        periodic: false,
        independent_volume: None,
        solvent_distance: Some(reglyco_density::site_likelihood::SOLVENT_DISTANCE),
    };
    let env: Vec<SiteEnvironmentAtom> = site
        .environment
        .iter()
        .map(|a| SiteEnvironmentAtom {
            position: a.position,
            atomic_number: a.atomic_number,
        })
        .collect();
    let (origin, dims) = SiteLikelihood::box_geometry(site.anchor[2], &options);
    let observed = observed.unwrap_or_else(|| {
        let mut b = SiteBox::zeros(origin, 0.5, dims);
        splat(&env, &mut b, 0.81);
        b
    });
    let lik = SiteLikelihood::from_observed_box(observed, site.anchor[2], &env, options).unwrap();
    let grid_box = (lik.obs_blur.origin, lik.obs_blur.spacing, lik.obs_blur.dims);
    let vocab: glycoflow_core::Vocab = serde_json::from_value(
        serde_json::json!({"atom_names": [], "residues": [], "link_codes": []}),
    )
    .unwrap();
    SiteProblem::new(
        site,
        glycan,
        &vocab,
        Box::new(DensityObservation::new(lik)),
        grid_box,
        14.0,
        &ProblemOptions::default(),
    )
    .unwrap()
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)"]
fn objective_gradients_match_finite_differences() {
    let site = site();
    let draft = problem(&site, None);
    let nt = draft.n_torsions;
    let template_tau: Vec<f64> = draft
        .glycan
        .torsions(&draft.glycan.templates[0])
        .iter()
        .map(|v| *v as f64)
        .collect();
    let truth = Pose {
        tau: template_tau.clone(),
        psi: 3.0,
        phi: -1.4,
        template: 0,
    };
    // observed map: environment + the true glycan (+ a little structured noise)
    let x_truth = draft.place(&truth);
    let mut atoms: Vec<SiteEnvironmentAtom> = site
        .environment
        .iter()
        .map(|a| SiteEnvironmentAtom {
            position: a.position,
            atomic_number: a.atomic_number,
        })
        .collect();
    for (i, p) in x_truth.iter().enumerate() {
        if draft.keep[i] {
            let z = match draft.glycan.elements[i].as_str() {
                "C" => 6.0,
                "N" => 7.0,
                _ => 8.0,
            };
            atoms.push(SiteEnvironmentAtom {
                position: *p,
                atomic_number: z,
            });
        }
    }
    let lik = draft.observation.density().unwrap();
    let mut observed = SiteBox::zeros(lik.obs_blur.origin, 0.5, lik.obs_blur.dims);
    splat(&atoms, &mut observed, 0.81);
    let mut rng = SplitMix64::new(11);
    for v in &mut observed.data {
        *v += (rng.uniform_f64() as f32 - 0.5) * 0.02;
    }
    let mut problem = problem(&site, Some(observed));
    let samples: Vec<f64> = (0..64)
        .flat_map(|_| {
            template_tau
                .iter()
                .map(|t| t + (rng.uniform_f64() - 0.5) * 0.8)
                .collect::<Vec<_>>()
        })
        .collect();
    problem.prior = Some(MarginalPrior::new(samples, nt, 12.0));

    let mut poses = vec![truth.clone()];
    for k in 0..4 {
        let spread = [0.15, 0.4, 1.0, 3.0][k];
        poses.push(Pose {
            tau: template_tau
                .iter()
                .map(|t| t + (rng.uniform_f64() - 0.5) * spread)
                .collect(),
            psi: 3.0 + (rng.uniform_f64() - 0.5) * 0.4,
            phi: -1.4 + (rng.uniform_f64() - 0.5) * spread,
            template: k % problem.n_templates(),
        });
    }
    let truth_terms = problem.evaluate(&truth, false).terms;
    assert!(
        truth_terms.loglik > 0.0,
        "the true pose explains the synthetic map"
    );
    let mut active = [false; 4];
    let mut checked = 0;
    for (k, pose) in poses.iter().enumerate() {
        let ev = problem.evaluate(pose, true);
        let t = ev.terms;
        active[0] |= t.loglik > 0.0;
        active[1] |= t.e_env > 0.0;
        active[2] |= t.e_self > 0.0;
        active[3] |= t.e_prior != 0.0;
        if k > 0 {
            assert!(
                t.loglik < truth_terms.loglik,
                "pose {k} explains the map better than the truth"
            );
        }
        // the trilinear interpolation of the blurred map has gradient kinks on its grid planes: a
        // central difference across one is not the derivative (as in `parity.rs`). A step of eps
        // moves an atom by at most ~2e-5 A (4e-5 grid units); with residue library v2 the true pose
        // puts a C1 3.7e-6 grid units from a plane.
        let lik = problem.observation.density().unwrap();
        let (origin, h) = (lik.obs_blur.origin, lik.obs_blur.spacing);
        let on_plane = ev.x.iter().enumerate().any(|(i, a)| {
            problem.keep[i]
                && (0..3).any(|d| {
                    let u = (a[d] - origin[d]) / h;
                    (u - u.round()).abs() < 1e-4
                })
        });
        if on_plane {
            println!(
                "pose {k}: an atom lies within 1e-4 grid units of a grid plane; finite differences skipped"
            );
            continue;
        }
        checked += 1;
        let g = ev.grad.unwrap();
        let eps = 1e-6;
        let total = |p: &Pose| problem.evaluate(p, false).terms.total;
        let check = |label: String, analytic: f64, plus: Pose, minus: Pose| {
            let fd = (total(&plus) - total(&minus)) / (2.0 * eps);
            let tol = 1e-4 * fd.abs().max(analytic.abs()).max(1.0);
            assert!(
                (analytic - fd).abs() <= tol,
                "pose {k} {label}: analytic {analytic} vs finite difference {fd} (terms {t:?})"
            );
        };
        for i in 0..nt {
            let (mut plus, mut minus) = (pose.clone(), pose.clone());
            plus.tau[i] += eps;
            minus.tau[i] -= eps;
            check(format!("dE/dtau[{i}]"), g.tau[i], plus, minus);
        }
        let (mut plus, mut minus) = (pose.clone(), pose.clone());
        plus.psi += eps;
        minus.psi -= eps;
        check("dE/dpsi_N".into(), g.psi, plus, minus);
        let (mut plus, mut minus) = (pose.clone(), pose.clone());
        plus.phi += eps;
        minus.phi -= eps;
        check("dE/dphi_N".into(), g.phi, plus, minus);
    }
    assert_eq!(
        active, [true; 4],
        "every objective term is exercised (density, env, self, prior)"
    );
    assert!(
        checked >= 4,
        "only {checked} of 5 poses away from grid planes"
    );
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)"]
fn attachment_reproduces_the_requested_angles() {
    let site = site();
    let problem = problem(&site, None);
    let tau: Vec<f64> = problem
        .glycan
        .torsions(&problem.glycan.templates[1])
        .iter()
        .map(|v| *v as f64)
        .collect();
    for (psi, phi) in [(3.1, -1.2), (2.7, 0.4), (-2.9, 2.5)] {
        let x = problem.place(&Pose {
            tau: tau.clone(),
            psi,
            phi,
            template: 1,
        });
        let (p, f) = problem.attachment_angles(&x);
        assert!(
            (p - psi).abs() < 1e-9 && (f - phi).abs() < 1e-9,
            "({p}, {f}) vs ({psi}, {phi})"
        );
        let link = site.anchor[2];
        let c1 = x[problem.c1];
        let bond =
            ((c1[0] - link[0]).powi(2) + (c1[1] - link[1]).powi(2) + (c1[2] - link[2]).powi(2))
                .sqrt();
        assert!((bond - 1.45).abs() < 1e-9);
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)"]
fn templates_take_the_monomer_library_geometry() {
    let site = site();
    let p = problem(&site, None);
    let distance = |x: &[[f64; 3]], i: usize, j: usize| {
        (0..3)
            .map(|k| (x[i][k] - x[j][k]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    // every heavy-atom bond of these sugars and of their links is in the library
    assert_eq!(p.ideal.coverage(&p.glycan), 1.0);
    let raw = build_glycan(&library(), SEQUENCE, 4, 0).unwrap();
    for (t, template) in p.templates.iter().enumerate() {
        let (mut bonds, mut angles, mut before) = (0.0f64, 0.0f64, 0.0f64);
        for &(i, j, bond, ideal) in &p.ideal.pairs {
            let Some(d0) = ideal else { continue };
            let off = (distance(template, i, j) - d0).abs();
            if bond {
                bonds = bonds.max(off);
                let x: Vec<[f64; 3]> = raw.templates[t].iter().map(|v| v.map(f64::from)).collect();
                before = before.max((distance(&x, i, j) - d0).abs());
            } else {
                angles = angles.max(off);
            }
        }
        println!(
            "template {t}: bonds off by {bonds:.4} A at most (library frame: {before:.4}), 1-3 distances by {angles:.4}"
        );
        assert!(
            bonds < 0.002,
            "template {t}: a bond is {bonds} A off its ideal length"
        );
        assert!(
            angles < 0.005,
            "template {t}: a 1-3 distance is {angles} A off"
        );
    }
    let at = |path: &str, name: &str| {
        (0..p.n_atoms)
            .find(|&i| p.glycan.res_paths[i] == path && p.glycan.atom_names[i] == name)
            .unwrap()
    };
    let x = &p.templates[0];
    assert!((distance(x, at("r", "C2"), at("r", "N2")) - 1.448).abs() < 0.005);
    // the aglycone oxygen stands at the link atom's distance
    assert!((distance(x, p.o1, p.c1) - p.bond).abs() < 0.005);
    // and the poses built on a template keep its hand
    let r = reglyco_glycoflow::cartesian::Restraints::new(&p, 0, &Default::default());
    // (an amide stays as the template has it: its torsion is restrained)
    let amide = |q: &[usize; 4]| {
        p.ideal
            .amide_torsions
            .iter()
            .any(|(a, _)| a[1..3] == q[1..3])
    };
    let tau = p.glycan.topology.quads[..p.n_torsions]
        .iter()
        .map(|q| match amide(q) {
            true => reglyco_glycoflow::problem::dihedral(x[q[0]], x[q[1]], x[q[2]], x[q[3]]),
            false => 0.3,
        })
        .collect();
    let pose = Pose {
        tau,
        psi: 3.0,
        phi: -1.5,
        template: 0,
    };
    let placed = p.place(&pose);
    println!(
        "restraint energy of a placed pose: {:.3}",
        r.energy(&placed, None)
    );
    assert!(r.energy(&placed, None) < 2.0);
}

/// The synthetic site with a map of a known glycan pose (the pose of `objective_gradients_...`), a
/// marginal prior around it and five starts at growing distance from it.
fn site_with_glycan() -> (SiteProblem, Vec<Pose>) {
    let site = site();
    let draft = problem(&site, None);
    let nt = draft.n_torsions;
    let template_tau: Vec<f64> = draft
        .glycan
        .torsions(&draft.glycan.templates[0])
        .iter()
        .map(|v| *v as f64)
        .collect();
    let truth = Pose {
        tau: template_tau.clone(),
        psi: 3.0,
        phi: -1.4,
        template: 0,
    };
    let x_truth = draft.place(&truth);
    let mut atoms: Vec<SiteEnvironmentAtom> = site
        .environment
        .iter()
        .map(|a| SiteEnvironmentAtom {
            position: a.position,
            atomic_number: a.atomic_number,
        })
        .collect();
    for (i, p) in x_truth.iter().enumerate() {
        if draft.keep[i] {
            let z = match draft.glycan.elements[i].as_str() {
                "C" => 6.0,
                "N" => 7.0,
                _ => 8.0,
            };
            atoms.push(SiteEnvironmentAtom {
                position: *p,
                atomic_number: z,
            });
        }
    }
    let lik = draft.observation.density().unwrap();
    let mut observed = SiteBox::zeros(lik.obs_blur.origin, 0.5, lik.obs_blur.dims);
    splat(&atoms, &mut observed, 0.81);
    let mut rng = SplitMix64::new(11);
    for v in &mut observed.data {
        *v += (rng.uniform_f64() as f32 - 0.5) * 0.02;
    }
    let mut problem = problem(&site, Some(observed));
    let samples: Vec<f64> = (0..64)
        .flat_map(|_| {
            template_tau
                .iter()
                .map(|t| t + (rng.uniform_f64() - 0.5) * 0.8)
                .collect::<Vec<_>>()
        })
        .collect();
    problem.prior = Some(MarginalPrior::new(samples, nt, 12.0));
    problem.w_env = 10.0;
    problem.w_self = 10.0;
    let starts = (0..5)
        .map(|k| {
            let spread = [0.15, 0.4, 1.0, 2.0, 3.0][k];
            Pose {
                tau: template_tau
                    .iter()
                    .map(|t| t + (rng.uniform_f64() - 0.5) * spread)
                    .collect(),
                psi: 3.0 + (rng.uniform_f64() - 0.5) * 0.4,
                phi: -1.4 + (rng.uniform_f64() - 0.5) * spread,
                template: k % problem.n_templates(),
            }
        })
        .collect();
    (problem, starts)
}

/// The refinement loop before early stopping (one pose at a time, every step; PyTorch's Adam),
/// with the lowest objective after every step.
fn refine_reference(
    problem: &SiteProblem,
    start: &Pose,
    steps: usize,
    lr: f64,
) -> ((Pose, f64), Vec<f64>) {
    let nt = start.tau.len();
    let mut params: Vec<f64> = start
        .tau
        .iter()
        .copied()
        .chain([start.psi, start.phi])
        .collect();
    let (mut m, mut v) = (vec![0.0; params.len()], vec![0.0; params.len()]);
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut lowest = Vec::new();
    for t in 1..=steps {
        let pose = Pose {
            tau: params[..nt].to_vec(),
            psi: params[nt],
            phi: params[nt + 1],
            template: start.template,
        };
        let ev = problem.evaluate(&pose, true);
        let e = ev.terms.total;
        if best.as_ref().is_none_or(|(_, b)| e < *b) {
            best = Some((params.clone(), e));
        }
        lowest.push(best.as_ref().unwrap().1);
        let g = ev.grad.unwrap();
        let grad: Vec<f64> = g.tau.iter().copied().chain([g.psi, g.phi]).collect();
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let (bc1, bc2) = (1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32));
        for i in 0..params.len() {
            m[i] = b1 * m[i] + (1.0 - b1) * grad[i];
            v[i] = b2 * v[i] + (1.0 - b2) * grad[i] * grad[i];
            params[i] -= lr / bc1 * m[i] / (v[i].sqrt() / bc2.sqrt() + eps);
        }
    }
    let (p, e) = best.unwrap();
    let wrap = glycoflow_core::geometry::wrap;
    (
        (
            Pose {
                tau: p[..nt].iter().map(|v| wrap(*v)).collect(),
                psi: wrap(p[nt]),
                phi: wrap(p[nt + 1]),
                template: start.template,
            },
            e,
        ),
        lowest,
    )
}

fn same_pose(a: &(Pose, f64), b: &(Pose, f64)) -> bool {
    a.0.tau == b.0.tau && a.0.psi == b.0.psi && a.0.phi == b.0.phi && a.1 == b.1
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)"]
fn refinement_without_early_stopping_is_the_loop_before_it() {
    let (mut problem, starts) = site_with_glycan();
    let (steps, lr) = (60, 0.03);
    let reference: Vec<(Pose, f64)> = starts
        .iter()
        .map(|s| refine_reference(&problem, s, steps, lr).0)
        .collect();
    // no rule: every pose on its own
    let plain = refine(&problem, &starts, steps, lr);
    // a rule that never fires: the batch in step with itself
    problem.early_stop = Some(EarlyStop {
        tol: 0.1,
        patience: steps + 1,
    });
    let stepped = refine(&problem, &starts, steps, lr);
    for k in 0..starts.len() {
        assert!(
            same_pose(&plain[k], &reference[k]),
            "pose {k}: plain loop differs"
        );
        assert!(
            same_pose(&stepped[k], &reference[k]),
            "pose {k}: batch loop differs"
        );
    }
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)"]
fn early_stopping_ends_the_batch_by_the_reference_rule() {
    let (mut problem, starts) = site_with_glycan();
    let (steps, lr, rule) = (
        400,
        0.06,
        EarlyStop {
            tol: 0.1,
            patience: 10,
        },
    );
    problem.early_stop = Some(rule);
    let before = problem.counter.snapshot().objective_gradient_evaluations;
    let stopped = refine(&problem, &starts, steps, lr);
    let done = (problem.counter.snapshot().objective_gradient_evaluations - before) as usize
        / starts.len();
    assert!(done < steps, "the batch should settle within {steps} steps");
    // the result is that of `done` plain steps
    let traces: Vec<((Pose, f64), Vec<f64>)> = starts
        .iter()
        .map(|s| refine_reference(&problem, s, steps, lr))
        .collect();
    for (k, s) in starts.iter().enumerate() {
        let short = refine_reference(&problem, s, done, lr).0;
        assert!(
            same_pose(&stopped[k], &short),
            "pose {k}: not the pose of {done} steps"
        );
    }
    // `search.STOP` of the reference: at step k (every `patience` steps, the first check sets the
    // reference) stop when no pose's lowest value fell by more than tol since the last check
    let lowest_before = |k: usize| -> Vec<f64> { traces.iter().map(|t| t.1[k - 1]).collect() };
    let mut reference: Option<Vec<f64>> = None;
    let mut expected = steps;
    let mut k = rule.patience;
    while k < steps {
        let now = lowest_before(k);
        if let Some(r) = &reference {
            let gain = r
                .iter()
                .zip(&now)
                .map(|(a, b)| a - b)
                .fold(f64::NEG_INFINITY, f64::max);
            if gain <= rule.tol {
                expected = k;
                break;
            }
        }
        reference = Some(now);
        k += rule.patience;
    }
    assert_eq!(
        done, expected,
        "stopped after {done} steps, the rule says {expected}"
    );
    println!("early stopping: {done} of {steps} steps");
}

#[test]
#[ignore = "needs GLYCOFLOW_MODEL (licensed GlycoFlow model directory with residue_library.json)"]
fn cartesian_batch_is_the_single_refinement_and_stops_by_the_rule() {
    use reglyco_glycoflow::cartesian::{RestraintOptions, cartesian_refine, cartesian_refine_all};
    let (mut problem, starts) = site_with_glycan();
    problem.w_env = 100.0;
    problem.w_self = 100.0;
    let xs: Vec<Vec<[f64; 3]>> = starts.iter().map(|p| problem.place(p)).collect();
    let templates: Vec<usize> = starts.iter().map(|p| p.template).collect();
    let options = RestraintOptions::default();
    let (steps, lr) = (300, 0.005);
    let single = |problem: &SiteProblem, n: usize| -> Vec<_> {
        xs.iter()
            .zip(&templates)
            .map(|(x, &t)| cartesian_refine(problem, x, t, n, lr, &options))
            .collect()
    };
    let same = |a: &reglyco_glycoflow::cartesian::CartesianFit,
                b: &reglyco_glycoflow::cartesian::CartesianFit| {
        a.x == b.x && a.total == b.total && a.psi == b.psi
    };
    let reference = single(&problem, steps);
    let plain = cartesian_refine_all(&problem, &xs, &templates, steps, lr, &options);
    problem.early_stop = Some(EarlyStop {
        tol: 0.1,
        patience: steps + 1,
    });
    let stepped = cartesian_refine_all(&problem, &xs, &templates, steps, lr, &options);
    for k in 0..xs.len() {
        assert!(
            same(&plain[k], &reference[k]),
            "pose {k}: batch without a rule differs"
        );
        assert!(
            same(&stepped[k], &reference[k]),
            "pose {k}: batch in step differs"
        );
    }
    // the fit's rule, and looser ones that end this small problem early
    let mut stops = 0;
    for tol in [0.1, 1.0, 10.0] {
        problem.early_stop = Some(EarlyStop { tol, patience: 10 });
        let before = problem.counter.snapshot().objective_gradient_evaluations;
        let stopped = cartesian_refine_all(&problem, &xs, &templates, steps, lr, &options);
        let done = (problem.counter.snapshot().objective_gradient_evaluations - before) as usize
            / xs.len();
        let short = single(&problem, done);
        for k in 0..xs.len() {
            assert!(
                same(&stopped[k], &short[k]),
                "tol {tol}, pose {k}: not the pose of {done} steps"
            );
        }
        // the rule is asked after the step: a stop comes right after a check (step 10k, k >= 2)
        assert!(
            done == steps || (done % 10 == 1 && done > 20),
            "tol {tol}: stopped after {done} steps"
        );
        stops += usize::from(done < steps);
        println!("Cartesian early stopping, tol {tol}: {done} of {steps} steps");
    }
    assert!(stops > 0, "no tolerance ended the refinement early");
}
