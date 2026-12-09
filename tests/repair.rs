use std::collections::BTreeMap;

use glysys::{BuildOptions, SystemBuilder, read_pdb_str};
use reglyco::{
    AttachmentRequest, BuildRequest, GlycanConformer, GlycosylationSite, build,
    relax::repair::{RepairOptions, RepairOutcome, find_sites, repair, site_geometry},
};

const GLYCAN: &str = include_str!("fixtures/glycan.pdb");
const PROTEIN: &str = include_str!("fixtures/protein.pdb");

fn glycoprotein() -> glysys::Structure {
    let options = BuildOptions {
        lone_residues: true,
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let builder = SystemBuilder::new(options.clone()).unwrap();
    build(
        BuildRequest {
            protein: read_pdb_str(PROTEIN, &options).unwrap(),
            attachments: vec![AttachmentRequest {
                site: GlycosylationSite::new("A", 1),
                conformer: GlycanConformer::new(read_pdb_str(GLYCAN, &options).unwrap()),
            }],
            parameterize: false,
        },
        &builder,
    )
    .unwrap()
    .structure
}

#[test]
fn finds_the_glycan_on_its_asparagine() {
    let structure = glycoprotein();
    let sites = find_sites(&structure);
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].anchor.to_string(), "A:1");
    assert!(!sites[0].glycan.is_empty());
    let geometry = site_geometry(&structure, &sites[0]).unwrap();
    assert!((1.2..1.7).contains(&geometry.link_bond), "{geometry:?}");
}

#[test]
fn repair_moves_only_the_site_and_keeps_it_close_to_where_it_was() {
    let structure = glycoprotein();
    let options = RepairOptions {
        max_iterations: 20,
        ..RepairOptions::default()
    };
    let mut seen = Vec::new();
    let result = repair(&structure, &options, |event| {
        seen.push((event.index, event.total))
    })
    .unwrap();
    assert_eq!(seen, vec![(0, 1)]);
    let RepairOutcome::Repaired {
        before,
        after,
        root_shift,
        glycan_shift,
        glycan_residues,
        ..
    } = &result.sites[0].outcome
    else {
        panic!("not repaired: {:?}", result.sites[0].outcome);
    };
    assert_eq!(*glycan_residues, result.sites[0].site.glycan.len());
    // The tether keeps the pose: a restrained minimization, not a rebuild.
    assert!(
        *root_shift < 0.5 && *glycan_shift < 0.5,
        "{root_shift} {glycan_shift}"
    );
    assert!((1.38..1.50).contains(&after.link_bond), "{after:?}");
    assert!(
        after.amide_deviation <= before.amide_deviation.max(15.0),
        "{before:?} {after:?}"
    );
    assert!(after.worst_ring_theta < 30.0, "{after:?}");

    // Every atom of the input is still there; the backbone and the other chain have not moved.
    let before_atoms = structure
        .iter_atoms()
        .map(|atom| ((atom.residue.clone(), atom.name.to_string()), atom.position))
        .collect::<BTreeMap<_, _>>();
    let after_atoms = result
        .structure
        .iter_atoms()
        .map(|atom| ((atom.residue.clone(), atom.name.to_string()), atom.position))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(before_atoms.len(), after_atoms.len());
    let mut moved = 0;
    for ((residue, name), position) in &before_atoms {
        let now = after_atoms[&(residue.clone(), name.clone())];
        let shift = ((now.x - position.x).powi(2)
            + (now.y - position.y).powi(2)
            + (now.z - position.z).powi(2))
        .sqrt();
        if residue.chain == "B" || matches!(name.as_str(), "N" | "CA" | "C" | "O") {
            assert!(shift < 1.0e-9, "{residue} {name} moved {shift}");
        } else if shift > 1.0e-6 {
            moved += 1;
        }
    }
    assert!(moved > 10, "only {moved} atoms moved");

    // The report is what the browser reads.
    let json = serde_json::to_value(&result.sites[0]).unwrap();
    assert_eq!(json["status"], "repaired");
    assert_eq!(json["site"]["anchor"]["chain"], "A");
    assert!(json["after"]["link_bond"].is_number());
}

#[test]
fn a_structure_without_glycans_has_nothing_to_repair() {
    let options = BuildOptions {
        lone_residues: true,
        add_water: false,
        add_ions: false,
        ..BuildOptions::default()
    };
    let protein = read_pdb_str(PROTEIN, &options).unwrap();
    let result = repair(&protein, &RepairOptions::default(), |_| {}).unwrap();
    assert!(result.sites.is_empty());
}
