//! Python fp32 parity for the released A400 bridge-angle checkpoint.
//! Set GLYCOFLOW_FM_DIR to its Rust assets and GLYCOFLOW_FM_PARITY to the exported reference data.

use std::path::Path;

use candle_core::Device;
use glycoflow_core::model::Precision;
use glycoflow_core::sampler::{SampleOptions, Sampler};
use glycoflow_core::{Glycan, ModelMeta, ResidueLibrary, TorsionFlowNet};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    sequence: String,
    template: Vec<f32>,
    tau: Vec<f32>,
    q: Vec<f32>,
    bridge: Vec<f32>,
    input_coords: Vec<f32>,
    times: Vec<f32>,
    v: Vec<f32>,
    vq: Vec<f32>,
    vb: Vec<f32>,
    coords: Vec<f32>,
    final_tau: Vec<f32>,
    tri: Vec<usize>,
}

fn points(data: &[f32]) -> Vec<[f32; 3]> {
    data.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()
}

fn compare(label: &str, actual: &[f32], expected: &[f32], tolerance: f32, periodic: bool) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| {
            assert!(a.is_finite());
            let d = a - e;
            if periodic {
                glycoflow_core::geometry::wrap(d).abs()
            } else {
                d.abs()
            }
        })
        .fold(0.0_f32, f32::max);
    println!("{label}: max error {error:.6}");
    assert!(error < tolerance, "{label}: {error} >= {tolerance}");
}

#[test]
fn python_a400_bridge_flow() {
    let (Ok(dir), Ok(reference)) = (
        std::env::var("GLYCOFLOW_FM_DIR"),
        std::env::var("GLYCOFLOW_FM_PARITY"),
    ) else {
        eprintln!("Skipping A400 parity. Set GLYCOFLOW_FM_DIR and GLYCOFLOW_FM_PARITY.");
        return;
    };
    let read = |name| std::fs::read(Path::new(&dir).join(name)).unwrap();
    let meta =
        ModelMeta::from_json_str(std::str::from_utf8(&read("glycoflow.json")).unwrap()).unwrap();
    let model = TorsionFlowNet::from_safetensors(
        &read("glycoflow.safetensors"),
        meta.config,
        &Device::Cpu,
        Precision::F32,
    )
    .unwrap();
    let library = ResidueLibrary::from_json_slice(&read("residue_library.json")).unwrap();
    let cases: Vec<Reference> = serde_json::from_slice(&std::fs::read(reference).unwrap()).unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let glycan = Glycan::from_builds(&[library.build(&case.sequence, None).unwrap()]).unwrap();
        let sampler = Sampler::for_glycan(&model, &glycan, &meta.vocab).unwrap();
        let tri: Vec<_> = glycan
            .topology
            .bridges
            .iter()
            .flat_map(|&i| glycan.topology.quads[i][..3].iter().copied())
            .collect();
        assert_eq!(tri, case.tri, "{}", case.sequence);
        let (v, vq, vb) = sampler
            .velocity_geometry(
                &points(&case.input_coords),
                &case.tau,
                &case.times,
                Some(&case.q),
                &case.bridge,
            )
            .unwrap();
        compare("torsion velocity", &v, &case.v, 0.003, false);
        compare("ring velocity", &vq.unwrap(), &case.vq, 0.003, false);
        compare("bridge velocity", &vb, &case.vb, 0.003, false);
        let sampled = sampler
            .sample_geometry(
                &points(&case.template),
                &case.tau,
                &case.q,
                &case.bridge,
                SampleOptions {
                    steps: 8,
                    ..SampleOptions::default()
                },
            )
            .unwrap();
        compare(
            "sampled torsions",
            &sampled.torsions,
            &case.final_tau,
            0.015,
            true,
        );
        compare(
            "sampled coordinates",
            sampled.coords.as_flattened(),
            &case.coords,
            0.04,
            false,
        );
    }
}
