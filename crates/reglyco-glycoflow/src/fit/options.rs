//! The options of [`super::fit_site`]: the recipe of the PDB-wide database is the default.

use serde::{Deserialize, Serialize};

use crate::pipeline::FitPreset;
use crate::site::SymmetryMode;

use super::asn::AsnRing;

/// The size limits of the machine the fit runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// The settings of the database: the `standard` fit preset, no batch limits.
    #[default]
    Pdbwide,
    /// A browser tab: the `fast-safe` preset (a fifth to a tenth of the compute; same decisions at
    /// nearly every site), network batches of 32 conformers capped at 96 MB, crystal symmetry from the
    /// model's CRYST1 record (maps reach the page as boxes of the crystal's map).
    Browser,
}

/// Overrides of single numbers of the fit (experiments; none is set by default).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tuning {
    /// factor on the widths of the bond, angle and volume restraints
    pub sd: Option<f64>,
    /// width of the ring restraint (degrees; the recipe sets 5)
    pub ring: Option<f64>,
    pub cartesian_steps: Option<usize>,
    pub cartesian_lr: Option<f64>,
    /// log-likelihood margin of a different basin
    pub margin: Option<f64>,
    /// how much worse than the known positions a basin may explain the map (the recipe sets 0)
    pub known_guard: Option<f64>,
    pub known_share: Option<f64>,
}

/// The final refinement with the weight of the map raised.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DataWeightOptions {
    /// Largest weight; none: 32 for cryo-EM and off for X-ray (a crystal's map has its phases from
    /// the model, so a weighted map is fitted to noise; the glycan is refined against the
    /// diffraction data in the second step). Values of 1 or less switch it off.
    pub max: Option<f64>,
    pub steps: Option<usize>,
    pub bond_rmsd: Option<f64>,
    pub one_three_rmsd: Option<f64>,
    pub ring_rmsd: Option<f64>,
}

/// The rebuild of the asparagine side chain under the glycan (N-linked sites).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AsnOptions {
    /// the link at ND2 held as a bond and an angle in the rebuild, a refit with a bent link
    /// refused, a model with a bent link refined with it held and flagged
    pub link: bool,
    /// the reach (A) of the side chains tried under the glycan where it is
    pub reach: f64,
    /// also try side chains with the glycan moved under them
    pub move_glycan: bool,
    /// standard deviation (degrees) of the link torsion of a glycan moved under a side chain
    pub amide_sd: f64,
    /// side chains tried with the glycan moved, and how far apart in chi1 (degrees) two are
    pub trials_moved: usize,
    pub apart_moved: f64,
    /// take a trans link also where the residues the map supports pay for it
    pub force: bool,
    /// what a refit may do to the rings
    pub ring: AsnRing,
    /// a ring is off its chair beyond this (degrees, Cremer-Pople theta)
    pub ring_theta: f64,
    /// refuse a refit that bonds ND2 to the other face of the root than its label
    pub face: bool,
    /// the log-likelihood a rebuild may cost against the fit on the deposited side chain; none: no
    /// such rule
    pub never_worse: Option<f64>,
    /// take the chemistry's rebuild only where the map holds the glycan as well as before
    pub chemistry_holds: bool,
}

impl Default for AsnOptions {
    fn default() -> Self {
        Self {
            link: true,
            reach: 2.5,
            move_glycan: true,
            amide_sd: super::asn::ASN_AMIDE_SD,
            trials_moved: super::asn::ASN_TRIALS_MOVED,
            apart_moved: super::asn::ASN_APART_MOVED,
            force: false,
            ring: AsnRing::Refuse,
            ring_theta: super::asn::ASN_RING_THETA,
            face: true,
            never_worse: Some(super::asn::ASN_NEVER_WORSE),
            chemistry_holds: true,
        }
    }
}

/// The link between the anchor and the root of the glycan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LinkOptions {
    /// steps of the refinement with the link held (0 switches it off)
    pub steps: usize,
    /// the angle tolerance (degrees) of the model's own link at the anchors other than Asn
    pub model_angle_tolerance: f64,
    /// the refinement of an Asn link also starts from the deposit where the deposit's link is valid
    pub from_deposit: bool,
}

impl Default for LinkOptions {
    fn default() -> Self {
        Self {
            steps: 1200,
            model_angle_tolerance: super::link::MODEL_LINK_ANGLE_TOLERANCE,
            from_deposit: true,
        }
    }
}

/// The deposit floor: the model never scores below the deposit on the same map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FloorOptions {
    /// on or off; none: on at the anchors other than Asn
    pub enabled: Option<bool>,
    /// the floor also holds a model scored from a final model (off: the stage that made it has
    /// compared it with the deposit refined the same way)
    pub final_model: bool,
    /// the objective margin within which a model that mends the deposit's chemistry is kept
    pub tolerance: f64,
}

impl Default for FloorOptions {
    fn default() -> Self {
        Self {
            enabled: None,
            final_model: false,
            tolerance: super::link::FLOOR_TOLERANCE,
        }
    }
}

/// The anomer test at the anchors other than Asn: a deposited label that the deposit's own
/// geometry contradicts is tested against the other anomer in the map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnomerOptions {
    pub test: bool,
    /// the map decides only to this resolution (A), by method, and for glycans of at most this many
    /// residues
    pub max_resolution_xray: f64,
    pub max_resolution_em: f64,
    pub max_residues: usize,
}

impl Default for AnomerOptions {
    fn default() -> Self {
        Self {
            test: true,
            max_resolution_xray: super::link::ANOMER_MAX_RES_XRAY,
            max_resolution_em: super::link::ANOMER_MAX_RES_EM,
            max_residues: super::link::ANOMER_MAX_RESIDUES,
        }
    }
}

/// The deposited pose is the model for a site the caller marks (the reason, and whether it holds
/// whatever the deposit's chemistry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeepDeposit {
    pub reason: String,
    #[serde(default)]
    pub unconditional: bool,
}

/// Rules written for the next round of the database (`docs/pdb_wide_round3.md` of GlycoFlow). All
/// off by default: the default recipe is the live one (`RECIPE_VERSION`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Round3Options {
    /// keep the deposited pose where the deposit is chemically clean, for this site (the caller
    /// decides: the data prefer the deposit, from the diffraction data)
    pub keep_deposit: Option<KeepDeposit>,
    /// keep the deposited pose where no deposited residue is held by the map (placed and
    /// assessed, no search) and the deposit is clean
    pub keep_unsupported: bool,
    /// a cryo-EM map coarser than this (A): the deposit is the model, whatever its chemistry
    pub coarse_map_resolution: Option<f64>,
    /// tree paths of added residues that growth may not add (the caller's landscape check)
    pub grow_veto: Vec<String>,
    /// the root bonded from the other face than its label counts as a chemistry error of the
    /// deposit for the keep rules
    pub check_face: bool,
}

impl Default for Round3Options {
    fn default() -> Self {
        Self {
            keep_deposit: None,
            keep_unsupported: false,
            coarse_map_resolution: None,
            grow_veto: Vec::new(),
            check_face: true,
        }
    }
}

/// The options of [`super::fit_site`]. `FitOptions::default()` is the recipe of the PDB-wide
/// database (`RECIPE_VERSION`); [`FitOptions::browser`] is the same recipe at the size of a
/// browser tab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FitOptions {
    pub profile: Profile,
    /// the fit settings (the database was fitted with `standard`)
    pub preset: FitPreset,
    pub seed: u64,
    /// conformers of the ensemble past the density (0: none)
    pub members: usize,
    /// the label of the records' `recipe` field; none: [`super::RECIPE_VERSION`]
    pub label: Option<String>,
    /// cap (MB) on the activations of one network batch of conformers
    pub batch_memory_mb: Option<f64>,
    /// conformers per network batch
    pub batch: Option<usize>,
    pub symmetry: SymmetryMode,
    /// map resolution (A) and atom width; none: the model's REMARK 2 record, and calibrated on the
    /// protein around the site
    pub resolution: Option<f64>,
    pub sigma: Option<f64>,
    /// read deposits as they are: a stretched link, and a second glycan at the link atom
    pub lenient_links: bool,
    pub tuning: Tuning,
    pub data_weight: DataWeightOptions,
    pub asn: AsnOptions,
    pub link: LinkOptions,
    pub floor: FloorOptions,
    /// never leave the deposit for a pose the map likes less; none: on at the anchors other than Asn
    pub pose_guard: Option<bool>,
    pub anomer: AnomerOptions,
    /// grow the glycans of the anchors other than Asn along the engine's inference candidates
    pub grow_covalent: bool,
    /// also return the protein with the fitted glycan as PDB text (`SiteResult::fitted_pdb`)
    pub emit_structure: bool,
    pub round3: Round3Options,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Pdbwide,
            preset: FitPreset::Standard,
            seed: 0,
            members: 0,
            label: None,
            batch_memory_mb: None,
            batch: None,
            symmetry: SymmetryMode::Auto,
            resolution: None,
            sigma: None,
            lenient_links: true,
            tuning: Tuning::default(),
            data_weight: DataWeightOptions::default(),
            asn: AsnOptions::default(),
            link: LinkOptions::default(),
            floor: FloorOptions::default(),
            pose_guard: None,
            anomer: AnomerOptions::default(),
            grow_covalent: false,
            emit_structure: false,
            round3: Round3Options::default(),
        }
    }
}

impl FitOptions {
    /// Options from JSON, every field optional (missing ones are the recipe's).
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// The recipe at the size of a browser tab ([`Profile::Browser`]).
    pub fn browser() -> Self {
        Self {
            profile: Profile::Browser,
            preset: FitPreset::FastSafe,
            batch: Some(32),
            batch_memory_mb: Some(96.0),
            symmetry: SymmetryMode::Model,
            emit_structure: true,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_recipe_of_the_database() {
        let o = FitOptions::default();
        assert_eq!(o.profile, Profile::Pdbwide);
        assert_eq!(o.preset, FitPreset::Standard);
        assert!(o.lenient_links);
        assert_eq!(o.asn.never_worse, Some(2.0));
        assert_eq!(o.asn.ring, AsnRing::Refuse);
        assert!(o.asn.face && o.asn.link && o.asn.chemistry_holds);
        assert_eq!(o.link.steps, 1200);
        assert_eq!(o.link.model_angle_tolerance, 15.0);
        assert_eq!(o.floor.tolerance, 2.0);
        assert_eq!(o.floor.enabled, None);
        assert_eq!(o.pose_guard, None);
        assert!(o.anomer.test);
        // the rules of round 3 are off
        assert_eq!(o.round3.keep_deposit, None);
        assert!(!o.round3.keep_unsupported);
        assert_eq!(o.round3.coarse_map_resolution, None);
        assert!(o.round3.grow_veto.is_empty());
    }

    #[test]
    fn options_read_from_partial_json() {
        let o: FitOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(o, FitOptions::default());
        let o: FitOptions = serde_json::from_str(
            r#"{"preset": "fast-safe", "seed": 3, "asn": {"ring": "off", "never_worse": null},
                "round3": {"keep_unsupported": true}}"#,
        )
        .unwrap();
        assert_eq!(o.preset, FitPreset::FastSafe);
        assert_eq!(o.seed, 3);
        assert_eq!(o.asn.ring, AsnRing::Off);
        assert_eq!(o.asn.never_worse, None);
        assert!(o.asn.face);
        assert!(o.round3.keep_unsupported);
        let back: FitOptions = serde_json::from_str(&serde_json::to_string(&o).unwrap()).unwrap();
        assert_eq!(back, o);
    }

    #[test]
    fn the_browser_profile_is_the_recipe_at_browser_size() {
        let b = FitOptions::browser();
        let d = FitOptions::default();
        assert_eq!(b.profile, Profile::Browser);
        assert_eq!(b.preset, FitPreset::FastSafe);
        assert_eq!((b.batch, b.batch_memory_mb), (Some(32), Some(96.0)));
        assert_eq!(b.symmetry, SymmetryMode::Model);
        // nothing of the recipe's decisions differs
        assert_eq!(b.asn, d.asn);
        assert_eq!(b.link, d.link);
        assert_eq!(b.floor, d.floor);
        assert_eq!(b.anomer, d.anomer);
        assert_eq!(b.round3, d.round3);
    }
}
