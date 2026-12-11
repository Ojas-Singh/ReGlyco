//! ReGlyco Fit: the fit of one glycosylation site by the recipe of the PDB-wide database, as ONE
//! function ([`fit_site`]) that the browser, the command line and the batch runner all call.
//!
//! The recipe (`docs/fit.md` of the ReGlyco repository) starts from the deposited glycan: the
//! deposited tree with its core linkages and anomers corrected, a fit that also starts at the
//! deposited atoms (never worse than the deposit by the objective), the asparagine side chain
//! rebuilt under the glycan where the amide is cis (with its link, ring, face and never-worse
//! checks), the residues the map does not hold placed again by GlycoFlow, growth along the glycans
//! of the expression system, the link refined, the deposit floor of the other anchors, and a final
//! refinement with the map weighted up for cryo-EM. Every deposited residue stays in the model with
//! its verdict; added residues enter only when the map supports them.
//!
//! No file is read or written here: the caller gives the model, the map and the GlycoFlow model,
//! and gets the records back as values ([`SiteResult`]). X-ray maps are not refined against the
//! diffraction data here (the refinement of the glycan against the reflections is the named second
//! step of the recipe; its result comes back through [`FinalModel`]).
//!
//! The contract (inputs, options, outputs, the version string) is documented in
//! `docs/fit.md` and is additive-only: [`RECIPE_VERSION`] names the behaviour.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use web_time::Instant;

use glysys::{ResidueId, Structure};
use reglyco_density::DensityMap;

use crate::GlycoflowModel;
use crate::cartesian::{DataWeight, Restraints, cartesian_refine};
use crate::ensemble::EnsembleOptions;
use crate::evaluation::recovery;
use crate::infer::{
    CoreFault, CorrectedTree, DENSITY_GATE, N_GLYCAN_SUGGESTIONS, contains_tree, core_faults,
    corrected_tree, pruned_sequence, suggestions_for, with_anomers_flipped,
};
use crate::known::{CHAIR_TOLERANCE, GeometryError, KnownAtoms, hybrid, pose_from_atoms};
use crate::output::{PlacedGlycan, fitted_structure, glycan_pdb};
use crate::pipeline::PriorCache;
use crate::problem::{SiteProblem, V3, dihedral};
use crate::site::{DepositedGlycan, deposited_glycan_with, sequence_paths};
use crate::workflow::{SiteFit, WorkflowOptions, extend_one, extension_report, site_report};

mod asn;
mod assess;
mod final_model;
mod finder;
mod fitter;
mod link;
mod options;
mod verdicts;

pub use asn::AsnRing;
pub use final_model::FinalModel;
pub use finder::{FoundSite, find_deposited_glycan, find_sites};
pub use options::{
    AnomerOptions, AsnOptions, DataWeightOptions, FitOptions, FloorOptions, KeepDeposit,
    LinkOptions, Profile, Round3Options, Tuning,
};
pub use verdicts::{AsnVerdict, ErrorFlag, LinkVerdict, ResidueVerdict, Verdicts};

use asn::*;
use assess::*;
use fitter::Fitter;
use link::*;

type Error = Box<dyn std::error::Error>;

/// The version of the recipe: what [`fit_site`] does with the default options. It is written to
/// every record (`recipe_version`) and is the string to cite with the crate version. A change of
/// behaviour of the default options changes it.
pub const RECIPE_VERSION: &str = "fit-r2";

/// The version of ReGlyco Fit to cite: the library and the recipe it runs by default, e.g.
/// `reglyco-glycoflow 0.2.3, recipe fit-r2`.
pub fn version() -> String {
    format!(
        "reglyco-glycoflow {}, recipe {RECIPE_VERSION}",
        env!("CARGO_PKG_VERSION")
    )
}

/// The largest weight on the map in the final refinement of a cryo-EM site.
pub const CRYO_EM_DATA_WEIGHT: f64 = 32.0;

/// Fits of one site at most (the deposit's, then growth).
const MAX_FITS: usize = 6;

/// The host class (set by the preparation from the taxonomy of the source and of the host) of an
/// N-glycan that the source organism made itself and that is not a eukaryotic one.
pub const OWN_GLYCAN: &str = "own glycan (archaea, bacteria, giant virus)";

/// How the structure was determined (it sets the weight of the map in the final refinement).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    #[serde(rename = "X-ray")]
    Xray,
    #[serde(rename = "cryo-EM")]
    CryoEm,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Xray => "X-ray",
            Method::CryoEm => "cryo-EM",
        }
    }

    /// The method of a manifest's `method` field: `cryo-EM`, `EM` and `electron microscopy` are
    /// cryo-EM; anything else is X-ray.
    pub fn parse(name: &str) -> Self {
        match name.to_ascii_lowercase().as_str() {
            "cryo-em" | "cryoem" | "em" | "electron microscopy" => Method::CryoEm,
            _ => Method::Xray,
        }
    }
}

/// What [`fit_site`] reads.
pub struct FitInput<'a> {
    /// The model with the deposited glycan of the site (and every other residue near it): as the
    /// preparation of the database writes it, or the whole entry read without waters and ions.
    pub structure: &'a Structure,
    /// The PDB text of the model, for its CRYST1 and REMARK 2 records (crystal symmetry, resolution).
    pub structure_text: Option<&'a str>,
    /// The density map around the site: a cryo-EM map or an X-ray map (the database uses a
    /// glycan-omit 2mFo-DFc map).
    pub map: &'a DensityMap,
    /// The GlycoFlow model (weights, network and residue library).
    pub model: &'a GlycoflowModel,
    /// The glycan priors already drawn, shared by the fits of a batch (none: drawn per fit).
    pub priors: Option<PriorCache>,
    /// The residue of the site (the asparagine, serine, ... that carries the glycan).
    pub residue: ResidueId,
    /// The name of the site in the records (`ENTRY_A123`).
    pub label: &'a str,
    pub method: Method,
    /// The host class of the expression system (`mammalian`, `insect`, `plant`, `yeast`, ...;
    /// [`OWN_GLYCAN`]; none: not known), which picks the core correction and the glycans to grow to.
    pub host_class: Option<&'a str>,
    /// A final model of the site made by a later stage, to be scored by the records of the fit
    /// without a search (the second step of the recipe).
    pub final_model: Option<&'a FinalModel>,
    /// Watches every fit of the site as it runs (progress, search trajectories); none by default.
    pub observer: crate::observer::Observer,
    /// Called with the name of each step of the recipe as it starts (`deposit`, `link`, `asn`,
    /// `placement`, `growth`, `link at the asparagine`, `floor`, `done`).
    pub progress: Option<&'a dyn Fn(&str)>,
    /// A glycan to fit instead of the deposited one (GLYCAM sequence): the deposited residues that
    /// match the chosen tree (same position, same residue and anomer, from the root on) are the
    /// start of the fit, the others are fitted from the prior. The core corrections of the deposit
    /// do not apply to a chosen glycan, it is not grown, and it is not compared with the deposit's
    /// chemistry (the deposit floor). Its residues that are not the deposit's have origin `chosen`.
    pub sequence: Option<&'a str>,
    /// Extend: grow the glycan (the deposited one, or `sequence`) to this target by the recipe's
    /// growth rules and checks, the glycans of the expression system replaced by the target. The
    /// model holds the residues the map supports; with `FitOptions::members` the rest of the
    /// target is an ensemble (`SiteResult::extend`). The target must contain the glycan fitted.
    pub extend_to: Option<&'a str>,
}

impl<'a> FitInput<'a> {
    /// An input with the required parts; the others start empty (`priors`, `host_class`,
    /// `final_model`, `observer`, `progress`), which the caller may set as fields. Construct with
    /// this function and not with a struct literal: fields are added over time.
    pub fn new(
        structure: &'a Structure,
        structure_text: Option<&'a str>,
        map: &'a DensityMap,
        model: &'a GlycoflowModel,
        residue: ResidueId,
        label: &'a str,
        method: Method,
    ) -> Self {
        Self {
            structure,
            structure_text,
            map,
            model,
            priors: None,
            residue,
            label,
            method,
            host_class: None,
            final_model: None,
            observer: crate::observer::Observer::default(),
            progress: None,
            sequence: None,
            extend_to: None,
        }
    }
}

/// The extension of a site to a target glycan.
pub struct ExtendResult {
    /// the fit of the whole target (its problem and outcome give the ensemble's frame)
    pub fit: SiteFit,
    pub extension: crate::workflow::Extension,
}

/// What [`fit_site`] returns.
pub struct SiteResult {
    /// The result of the site as the database stores it (a `results.jsonl` row's `result`): every
    /// verdict, check and comparison, as JSON (documented in `docs/fit.md`).
    pub summary: Value,
    /// The report of the site (`<name>.json`): `name`, `summary`, `stages`, `fit`, `extend`.
    pub report: Value,
    /// The glycan alone as the database stores it (`<name>.pdb`, with the built residues in
    /// REMARK 250; for a rescored final model with its B-factors).
    pub model_pdb: String,
    /// With `FitOptions::emit_structure`: the protein (the asparagine side chain as rebuilt) with
    /// the fitted glycan, as PDB text.
    pub fitted_pdb: Option<String>,
    /// The decisions and verdicts of the summary, typed.
    pub verdicts: Verdicts,
    /// The result is that of a [`FinalModel`] (the file of the records is `<name>.final.*`).
    pub rescored: bool,
    /// With `FitInput::extend_to` and `FitOptions::members`: the fit of the whole target, started at
    /// the model, and the extension (what the map supports of it, and the ensemble of the rest).
    pub extend: Option<ExtendResult>,
    /// The fit the model is from (its problem, search outcome and naming), as `workflow::run`
    /// returns it: the selected basin `fit.outcome.basins[fit.outcome.best]` holds the model.
    pub fit: SiteFit,
}

impl SiteResult {
    /// The result as one JSON value for a caller on the other side of a wasm boundary: `summary`,
    /// `report`, `model_pdb`, `fitted_pdb` and `verdicts`.
    pub fn to_json(&self) -> Value {
        json!({
            "recipe_version": RECIPE_VERSION,
            "summary": self.summary,
            "report": self.report,
            "model_pdb": self.model_pdb,
            "fitted_pdb": self.fitted_pdb,
            "verdicts": self.verdicts,
            "rescored": self.rescored,
        })
    }
}

/// `CHAIN:NUM`, with an insertion code after the number when the residue has one.
pub fn parse_site(site: &str) -> Result<ResidueId, crate::FitError> {
    let (chain, rest) = site
        .split_once(':')
        .ok_or_else(|| crate::error::invalid("site must be CHAIN:NUM"))?;
    let digits = rest
        .rfind(|c: char| c.is_ascii_digit())
        .ok_or_else(|| crate::error::invalid("site has no residue number"))?;
    let (number, insertion) = rest.split_at(digits + 1);
    Ok(ResidueId {
        chain: chain.into(),
        number: number
            .parse()
            .map_err(|_| crate::error::invalid("site has no residue number"))?,
        insertion_code: insertion.chars().next(),
    })
}

fn parent(path: &str) -> Option<&str> {
    path.rsplit_once('/').map(|(p, _)| p)
}

/// Fit one site by the recipe. See the module documentation and `docs/fit.md`.
pub fn fit_site(input: &FitInput, options: &FitOptions) -> crate::Result<SiteResult> {
    fit_site_inner(input, options).map_err(|e| crate::error::invalid(e.to_string()))
}

/// Refit one site by the recipe (`docs/fit.md`); with `fin.final_model`, that final model takes
/// the place of the fits (steps 2 to 5), and the records are its own.
fn fit_site_inner(fin: &FitInput, opts: &FitOptions) -> Result<SiteResult, Error> {
    let (model, structure, map) = (fin.model, fin.structure, fin.map);
    let text = fin.structure_text;
    let method = fin.method.name();
    let name = fin.label;
    let rescore = fin.final_model;
    let input_method_is_cryo_em = fin.method == Method::CryoEm;
    let progress = |step: &str| {
        if let Some(f) = fin.progress {
            f(step)
        }
    };
    let (seed, members) = (opts.seed, opts.members);
    let residue = fin.residue.clone();
    let preset = opts.preset;
    let mut options = WorkflowOptions::with_preset(preset);
    options.fit.seed = seed;
    options.observer = fin.observer.clone();
    options.prior.cache = fin.priors.clone();
    if let Some(mb) = opts.batch_memory_mb.filter(|mb| *mb > 0.0) {
        options.problem.batch_memory_mb = Some(mb);
    }
    if let Some(batch) = opts.batch {
        options.problem.batch = Some(batch.max(1));
    }
    // a chair set where the deposit has a boat is held between its neighbours: with the wider default
    // the ring settles half-way, twisted, so the rings are held to their chair more tightly here
    options.fit.restraints.sd_ring = 5.0;
    // a model that leaves the known positions has to explain the map at least as well as they do:
    // a pose the map likes less is not taken for its conformation alone
    options.fit.known_guard = 0.0;
    options.resolution = opts.resolution;
    options.sigma = opts.sigma;
    let t = &opts.tuning;
    if let Some(s) = t.sd {
        options.fit.restraints.sd_bond *= s;
        options.fit.restraints.sd_angle *= s;
        options.fit.restraints.sd_volume *= s;
    }
    if let Some(s) = t.ring {
        options.fit.restraints.sd_ring = s;
    }
    if let Some(s) = t.cartesian_steps {
        options.fit.cartesian_steps = s;
    }
    if let Some(s) = t.cartesian_lr {
        options.fit.cartesian_lr = s;
    }
    if let Some(s) = t.margin {
        options.fit.alt_margin = s;
    }
    if let Some(s) = t.known_guard {
        options.fit.known_guard = s;
    }
    if let Some(s) = t.known_share {
        options.fit.known_share = s;
    }
    // the selected model is refined once more with the map weighted up, on the residues the map shows.
    // For a cryo-EM map this holds up in the half map the fit did not see; against a crystal's map, whose
    // phases come from the model, it fits noise (R-free rises), so those sites keep weight 1 here and get
    // their final refinement against the diffraction data.
    let default_weight = (fin.method == Method::CryoEm).then_some(CRYO_EM_DATA_WEIGHT);
    if let Some(max) = opts.data_weight.max.or(default_weight).filter(|&w| w > 1.0) {
        let mut weight = DataWeight::up_to(max);
        if let Some(s) = opts.data_weight.steps {
            weight.steps = s;
        }
        if let Some(s) = opts.data_weight.bond_rmsd {
            weight.bond_rmsd = s;
        }
        if let Some(s) = opts.data_weight.one_three_rmsd {
            weight.one_three_rmsd = s;
        }
        if let Some(s) = opts.data_weight.ring_rmsd {
            weight.ring_rmsd = s;
        }
        options.fit.data_weight = Some(weight);
    }
    let recipe_label = opts
        .label
        .clone()
        .unwrap_or_else(|| RECIPE_VERSION.to_string());
    options.site.symmetry = opts.symmetry;
    // deposits as they are: a stretched link and a second glycan at the link atom are read
    options.site.lenient_links = opts.lenient_links;
    let deposited =
        deposited_glycan_with(structure, &residue, true)?.ok_or("no deposited glycan")?;
    let deposited_sequence = deposited.glycam_sequence()?;
    let site_residue = structure
        .residues()
        .into_iter()
        .find(|r| r.id == residue)
        .map(|r| r.name)
        .ok_or("site residue not found")?;
    let host = fin.host_class.unwrap_or("");
    let n_linked = site_residue == "ASN";
    // an N-glycan made by an archaeon, a bacterium or a giant virus is not a eukaryotic one: none of
    // the rules of the eukaryotic core holds for it, so its tree is fitted as deposited and not grown
    let n_glycan = n_linked && host != OWN_GLYCAN;
    progress("deposit");
    // 1. the deposited tree with the core linkages and the anomers corrected
    let sequence_override = fin.sequence.map(str::to_string);
    let mut corrected = if let Some(chosen) = &sequence_override {
        // a glycan the caller chose: no correction of the deposit's core applies to it
        sequence_paths(chosen)?;
        CorrectedTree::unchanged(chosen)
    } else if n_glycan {
        corrected_tree(&deposited_sequence, host)?
    } else {
        CorrectedTree::unchanged(&deposited_sequence)
    };
    // the anchors other than Asn: the tolerance of the deposit floor and of the anomer test
    // (PDBWIDE_FLOOR_TOLERANCE), and the residues whose anomer label the deposit's own geometry
    // contradicts, whose two anomers the fit tests against the map (PDBWIDE_ANOMER_TEST=0|1)
    let tolerance = opts.floor.tolerance;
    let mismatched: BTreeSet<String> =
        if !n_linked && opts.anomer.test && sequence_override.is_none() {
            anomer_mismatches(
                model,
                structure,
                &residue,
                &site_residue,
                &deposited,
                &deposited_sequence,
            )
        } else {
            BTreeSet::new()
        };
    // a chosen glycan: the deposited residues that are in its tree, from the root on
    let matched: Option<BTreeSet<String>> = if sequence_override.is_some() {
        let dep = sequence_paths(&deposited_sequence)?;
        let chosen = sequence_paths(&corrected.sequence)?;
        let mut paths: Vec<&String> = chosen.keys().collect();
        paths.sort_by_key(|p| p.len());
        let mut m = BTreeSet::new();
        for p in paths {
            let linked = p == "r" || parent(p).is_some_and(|q| m.contains(q));
            if linked && dep.get(p) == chosen.get(p) {
                m.insert(p.clone());
            }
        }
        Some(m)
    } else {
        None
    };
    // the deposited atoms by the paths of the corrected tree
    let deposited_atoms: BTreeMap<(String, String), V3> = deposited
        .atoms
        .iter()
        .filter(|((path, _), _)| matched.as_ref().is_none_or(|m| m.contains(path)))
        .map(|((path, name), x)| {
            let path = corrected.moved.get(path).unwrap_or(path).clone();
            ((path, name.clone()), *x)
        })
        .collect();
    // how far a placed glycan is from the deposit, residue by residue of the corrected tree
    let moved_deposit = DepositedGlycan {
        residues: deposited
            .residues
            .iter()
            .filter(|r| matched.as_ref().is_none_or(|m| m.contains(&r.path)))
            .cloned()
            .collect(),
        atoms: deposited_atoms.clone(),
        duplicates: deposited.duplicates.clone(),
    };
    let from_deposit = |fit: &SiteFit, x: &[V3]| recovery(&fit.problem, &moved_deposit, x, &[]);
    // the glycans of the expression system (N-glycans) or the engine's inference candidates (other
    // anchors): what the model is named after, and what an N-glycan grows to
    let suggestions: &[(&str, &str)] = if n_linked && !n_glycan {
        &[]
    } else {
        suggestions_for(&site_residue, host)
    };
    // the other anchors are not grown: no expression system says what an O-glycan grows to
    let grow_covalent = opts.grow_covalent;
    // Extend: the target is the glycan to grow to, whatever the anchor; a chosen glycan is not grown
    let extend_to = fin.extend_to;
    let target_list: Vec<(&str, &str)> = extend_to.map(|t| ("target", t)).into_iter().collect();
    if let Some(t) = extend_to
        && !contains_tree(t, &corrected.sequence)?
    {
        return Err("the target of the extension does not contain the glycan fitted".into());
    }
    let growth: &[(&str, &str)] = if extend_to.is_some() {
        &target_list
    } else if sequence_override.is_some() {
        &[]
    } else if n_linked || grow_covalent {
        suggestions
    } else {
        &[]
    };
    // the glycan of a list that is the tree (told by `true`), or the first one that holds it
    let holding = |list: &[(&str, &str)], sequence: &str| {
        let holds = |big: &str, small: &str| contains_tree(big, small).unwrap_or(false);
        list.iter()
            .find(|(_, s)| holds(s, sequence) && holds(sequence, s))
            .map(|(n, _)| (n.to_string(), true))
            .or_else(|| {
                list.iter()
                    .find(|(_, s)| holds(s, sequence))
                    .map(|(n, _)| (n.to_string(), false))
            })
    };
    let mut protein = structure.clone();
    protein.remove_residues(&deposited.residue_ids());
    // the same with the side chain of the asparagine rebuilt (step 3)
    let rebuilt_protein: Structure;
    // or with the side chain of a final model (rescore)
    let final_protein: Structure;
    let refine = (options.fit.cartesian_lr, options.fit.restraints);
    let mut fitter = Fitter {
        structure,
        text,
        map,
        model,
        protein: &protein,
        residue: residue.clone(),
        options,
    };
    if let Some(side) = rescore.and_then(|r| r.asn.as_ref()) {
        final_protein = with_side_chain(&protein, &residue, side)?;
        fitter = fitter.moved(&final_protein, side);
    }
    // 2. the deposit's own glycan, also from its atoms; a residue with a corrected anomer only
    // takes its place from them, and so does one with a distorted ring; a cis N-acetyl group is
    // left out
    let deposit_tokens: BTreeMap<String, String> = sequence_paths(&corrected.sequence)?
        .into_iter()
        .map(|(path, (token, _))| (path, token))
        .collect();
    let deposit_atoms = KnownAtoms {
        atoms: deposited_atoms.clone(),
        rigid: BTreeSet::new(),
    };
    // C-mannose on Trp is 1C4 in crystals: no error
    let both_chairs = crate::anchor::anchor(&site_residue).is_some_and(|a| a.both_chairs);
    let geometry_errors = |atoms: &KnownAtoms, residues: &BTreeMap<String, String>| {
        let mut errors = atoms.geometry_errors(residues);
        errors.retain(|(path, error)| {
            !(both_chairs
                && path == "r"
                && matches!(error, GeometryError::Ring(t) if *t > 180.0 - CHAIR_TOLERANCE))
        });
        errors
    };
    let errors = geometry_errors(&deposit_atoms, &deposit_tokens);
    // the deposited atoms as the start of a fit of `tree`: a residue whose anomer it changes, or
    // that `rigid` names, only takes its place from them
    let known_for = |tree: &CorrectedTree, rigid: &BTreeSet<String>| {
        KnownAtoms {
            atoms: deposited_atoms.clone(),
            rigid: tree
                .changed
                .iter()
                .map(|c| c.0.clone())
                .chain(tree.relinked.iter().map(|c| c.1.clone()))
                .chain(rigid.iter().cloned())
                .collect(),
        }
        .without(&errors)
    };
    let t0 = Instant::now();
    // a residue whose anomer label the deposit's geometry contradicts: the label's anomer, placed
    // from the deposit as a rigid body (its anomeric centre would otherwise be built half-way
    // between the two configurations, with the link bent to make up for it), against the other
    // anomer, on the deposit's atoms as they are. The map decides: the other anomer when its
    // log-likelihood is higher by more than the tolerance and its objective is lower too;
    // otherwise the label stays.
    let mut anomer_test = Value::Null;
    // round-3 rule (`Round3Options::keep_unsupported`): a deposit none of whose residues the map
    // holds, with no chemistry error, is the model as deposited: it is placed and assessed (no
    // search), and the fit, which could only move residues the map says nothing about, is not run
    let mut early: Option<(SiteFit, Assessed)> = None;
    if rescore.is_none()
        && opts.round3.keep_unsupported
        && errors.is_empty()
        && corrected.changed.is_empty()
        && corrected.relinked.is_empty()
        && mismatched.is_empty()
        && let Ok((f, a)) = fitter.place_atoms(&corrected.sequence, &deposited_atoms, None)
    {
        let b = &f.outcome.basins[f.outcome.best];
        let none_held = residue_paths(&f).iter().all(|p| {
            !a.statistical.contains(p) && a.density.get(p).is_none_or(|d| *d < DENSITY_GATE)
        });
        let trans = !n_linked || b.pose.psi.to_degrees().abs() >= 90.0;
        let link_ok = !n_linked || asn_link_error(link_at(&f.problem, &b.x)).is_none();
        let face_ok = !n_linked
            || !opts.round3.check_face
            || sequence_paths(&corrected.sequence)?
                .get("r")
                .is_none_or(|(token, anomer)| {
                    root_face(&f.problem, &b.x, &format!("{token}{anomer}"))
                        .is_none_or(|(_, ok)| ok)
                });
        if none_held && trans && link_ok && face_ok {
            early = Some((f, a));
        }
    }
    let early_kept = early.is_some();
    let (mut fit, mut assessed) = match rescore {
        None if early.is_some() => early.take().expect("checked above"),
        None if !mismatched.is_empty() => {
            let label = fitter.fit(
                &corrected.sequence,
                Some(known_for(&corrected, &mismatched)),
            )?;
            let other_tree = with_anomers_flipped(&corrected.sequence, &mismatched)?;
            let other = fitter.fit(
                &other_tree.sequence,
                Some(known_for(&corrected, &BTreeSet::new())),
            )?;
            let terms = |f: &(SiteFit, Assessed)| f.0.outcome.basins[f.0.outcome.best].terms;
            let (l, o) = (terms(&label), terms(&other));
            let prefers = o.loglik > l.loglik + tolerance && o.total < l.total;
            // the map decides only where it can (a resolution limit per method), and only for a
            // glycan small enough that the two fits differ by the anomer and not by two searches
            // of a large tree (PDBWIDE_ANOMER_MAX_RES_XRAY / _EM, PDBWIDE_ANOMER_MAX_RESIDUES)
            let max_res = if method == "cryo-EM" {
                opts.anomer.max_resolution_em
            } else {
                opts.anomer.max_resolution_xray
            };
            let max_residues = opts.anomer.max_residues;
            let resolution = label.0.resolution;
            let residues = deposited.residues.len();
            let gate = if resolution > max_res {
                Some(format!(
                    "resolution {resolution:.2} A, beyond the {max_res} A to which the test decides"
                ))
            } else if residues > max_residues {
                Some(format!(
                    "{residues} residues: the two fits are two searches of the whole glycan, not the anomer alone"
                ))
            } else {
                None
            };
            let geometry = prefers && gate.is_none();
            anomer_test = json!({
                "paths": mismatched, "label": corrected.sequence, "geometry": other_tree.sequence,
                "loglik_label": l.loglik, "loglik_geometry": o.loglik,
                "objective_label": l.total, "objective_geometry": o.total,
                "tolerance": tolerance,
                "map_prefers": if prefers { "geometry" } else { "label" },
                "gate": gate,
                "chosen": if geometry { "geometry" } else { "label" },
            });
            if geometry {
                corrected = other_tree;
                other
            } else {
                label
            }
        }
        None => fitter.fit(
            &corrected.sequence,
            Some(known_for(&corrected, &BTreeSet::new())),
        )?,
        Some(r) => {
            // the anomers the first pass chose
            anomer_test = r.first["anomer_test"].clone();
            if anomer_test["chosen"]
                .as_str()
                .is_some_and(|c| c.starts_with("geometry"))
            {
                corrected = with_anomers_flipped(&corrected.sequence, &mismatched)?;
            }
            fitter.place(&corrected.sequence, r)?
        }
    };
    // a link the refinement left off its geometry (the bond or the angle at the link atom, C1
    // out of the Trp plane): the selected model refined further at weight 1, and kept when the
    // objective with the restraints is lower (PDBWIDE_LINK_STEPS steps, 0 switches it off). The
    // refinement of a start whose link is far off (a deposit's) can stop short of it.
    let mut link_polish = Value::Null;
    let link_steps = opts.link.steps;
    if !n_linked && rescore.is_none() && link_steps > 0 {
        let best = fit.outcome.best;
        let b = &fit.outcome.basins[best];
        if let Some((measure, value)) = model_link_error(&fit, &b.x) {
            let c = cartesian_refine(
                &fit.problem,
                &b.x,
                b.template,
                link_steps,
                refine.0,
                &refine.1,
            );
            let before = b.terms.total + b.e_restraint;
            let after = model_link_error(&fit, &c.x);
            let kept = c.total < before;
            link_polish = json!({
                "error": {"measure": measure, "value": value}, "steps": link_steps,
                "total_before": before, "total_after": c.total,
                "loglik_before": b.terms.loglik, "loglik_after": c.terms.loglik,
                "error_after": after.map(|(m, v)| json!({"measure": m, "value": v})),
                "kept": kept,
            });
            if kept {
                let p = &fit.problem;
                let pose = pose_from_atoms(p, |i| Some(c.x[i]), &fit.outcome.basins[best].pose);
                let basin = &mut fit.outcome.basins[best];
                basin.pose = pose;
                basin.x = c.x;
                basin.terms = c.terms;
                basin.e_restraint = c.e_restraint;
                assessed = assess(&fit, map, &fitter.options);
            }
        }
    }
    let mut fits = 1;
    let mut sequence = corrected.sequence.clone();
    let deposit_paths = residue_paths(&fit);
    let mut stages = vec![stage_record(
        "deposit",
        &sequence,
        &fit,
        &assessed,
        t0.elapsed().as_secs_f64(),
    )];
    // the deposited coordinates on the same map and objective (hydrogens and missing atoms on
    // ideal residues moved onto them), and the density of every deposited residue
    let compare = |fit: &SiteFit, assessed: &Assessed| -> Value {
        let p = &fit.problem;
        let start = KnownAtoms {
            atoms: deposited_atoms.clone(),
            rigid: BTreeSet::new(),
        }
        .on(p);
        let best = &fit.outcome.basins[fit.outcome.best];
        let pose = pose_from_atoms(p, |i| start.x[i], &best.pose);
        let x0 = hybrid(p, &p.place(&pose), &start);
        let (lr, restraints) = (refine.0, &refine.1);
        let d = cartesian_refine(p, &x0, pose.template, 0, lr, restraints);
        let f = cartesian_refine(p, &best.x, best.template, 0, lr, restraints);
        let mut density = BTreeMap::new();
        if let Some(l) = &assessed.levels {
            for path in &deposit_paths {
                let pts: Vec<V3> = deposited_atoms
                    .iter()
                    .filter(|((r, _), _)| r == path)
                    .map(|(_, x)| *x)
                    .collect();
                if let Some(v) = l.fraction(map, &pts) {
                    density.insert(path.clone(), v);
                }
            }
        }
        // bond and 1-3 distances between the deposited atoms, against the ideal ones
        let ideal = Restraints::new(p, pose.template, restraints);
        let geometry = |x: &[V3]| {
            let (mut sums, mut counts) = ([0.0; 2], [0usize; 2]);
            for &(i, j, d0, _, bond) in &ideal.pairs {
                if start.x[i].is_some() && start.x[j].is_some() {
                    let d = (0..3)
                        .map(|k| (x[i][k] - x[j][k]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        - d0;
                    sums[bond as usize] += d * d;
                    counts[bond as usize] += 1;
                }
            }
            [1, 0].map(|k| (sums[k] / counts[k].max(1) as f64).sqrt())
        };
        let side = |c: &crate::cartesian::CartesianFit| {
            let [bond_rmsd, one_three_rmsd] = geometry(&c.x);
            json!({
                "loglik": c.terms.loglik, "objective": c.terms.total,
                "prior": c.terms.e_prior,
                "bond_rmsd": bond_rmsd, "one_three_rmsd": one_three_rmsd,
                "clash": c.terms.e_env + c.terms.e_self,
            })
        };
        let away = from_deposit(fit, &best.x);
        json!({
            "deposit": side(&d), "fit": side(&f), "density_deposit": density,
            "density_fit": assessed.density,
            "from_deposit": best.from_known,
            "data_weight": best.data_weight,
            "ring_rmsd": Restraints::new(p, best.template, restraints).ring_rmsd(&best.x),
            "psi_n_deposit": pose.psi.to_degrees(),
            "matched_atoms": start.x.iter().filter(|x| x.is_some()).count(),
            "rmsd": away.full_rmsd,
            "core_rmsd": away.core_rmsd,
            "per_residue_rmsd": away.per_residue,
        })
    };
    let mut comparison = compare(&fit, &assessed);
    // rescore: the deposit's side of the comparison is the first pass's; how far the deposit's
    // log-likelihood is from it here tells whether this is the same map and the same objective
    let mut deposit_drift = None;
    if let Some(r) = rescore {
        let was = &r.first["comparison"];
        let loglik = |c: &Value| c["deposit"]["loglik"].as_f64();
        deposit_drift = loglik(&comparison)
            .zip(loglik(was))
            .map(|(now, was)| now - was);
        for k in [
            "deposit",
            "density_deposit",
            "from_deposit",
            "data_weight",
            "psi_n_deposit",
            "matched_atoms",
        ] {
            comparison[k] = was[k].clone();
        }
    }
    // never leave the deposit for a pose the map likes less (the anchors other than Asn;
    // PDBWIDE_POSE_GUARD=0|1 switches it): a selected basin that does not come from the
    // deposited coordinates and explains the map less well than the deposit itself (log-likelihood
    // on the same map) gives way to the best basin from the deposited coordinates. The engine's
    // own rule (known_guard) compares with that basin, which the restraints may have moved off
    // density the deposit holds with strained chemistry.
    let pose_guard = opts.pose_guard.unwrap_or(!n_linked);
    let mut pose_kept = Value::Null;
    // round-3 rule (`Round3Options`), off by default: keep the deposited pose where the deposit is
    // chemically clean. A site the caller marks (`keep_deposit`: the data prefer the deposit), or
    // with `keep_unsupported` a site none of whose deposited residues the map holds, or a cryo-EM
    // map coarser than `coarse_map_resolution`. The model is then the best basin from the deposited
    // coordinates (the deposit regularised in place), the steps that move or add residues (3 to 6)
    // are not run, and `keep_deposit` says why. A deposit with a chemistry error (a ring off its
    // chair, a cis N-acetyl or amide, an anomer or core linkage the correction changes, a link
    // outside its range, the root bonded from the wrong face) is not kept: the fit stays the model,
    // and `keep_deposit` records the refusal.
    let mut keep_deposit = Value::Null;
    let mut forced = false;
    let r3 = &opts.round3;
    if rescore.is_none()
        && (r3.keep_deposit.is_some() || r3.keep_unsupported || r3.coarse_map_resolution.is_some())
    {
        let coarse = r3
            .coarse_map_resolution
            .is_some_and(|limit| input_method_is_cryo_em && fit.resolution > limit);
        let listed = r3.keep_deposit.as_ref().map(|k| k.reason.as_str());
        let unconditional = coarse || r3.keep_deposit.as_ref().is_some_and(|k| k.unconditional);
        let unsupported = r3.keep_unsupported
            && deposit_paths.iter().all(|p| {
                !assessed.statistical.contains(p)
                    && assessed.density.get(p).is_none_or(|f| *f < DENSITY_GATE)
            });
        let reason = coarse
            .then_some("the map is too coarse to fit")
            .or(listed)
            .or(unsupported.then_some("no deposited residue is held by the map"));
        if early_kept {
            comparison["from_deposit"] = json!(true);
            keep_deposit = json!({
                "reason": "no deposited residue is held by the map", "kept": true,
                "shortcut": "the deposit placed and assessed, no search",
            });
            forced = true;
        }
        let known = fit
            .outcome
            .order
            .iter()
            .copied()
            .find(|&i| fit.outcome.basins[i].from_known);
        if let (Some(reason), Some(k), false) = (reason, known, early_kept) {
            let mut why: Vec<String> = errors
                .iter()
                .map(|(p, e)| match e {
                    GeometryError::Acetyl(_) => format!("acetyl {p}"),
                    GeometryError::Ring(_) => format!("ring {p}"),
                })
                .collect();
            why.extend(mismatched.iter().map(|p| format!("anomer {p}")));
            why.extend(
                corrected
                    .changed
                    .iter()
                    .map(|c| format!("corrected {}", c.0)),
            );
            why.extend(
                corrected
                    .relinked
                    .iter()
                    .map(|c| format!("relinked {}", c.1)),
            );
            let cis = comparison["psi_n_deposit"]
                .as_f64()
                .is_some_and(|p| n_linked && p.abs() < 90.0);
            if cis {
                why.push("cis link at the asparagine".to_string());
            }
            if why.is_empty() && n_linked {
                let kx = &fit.outcome.basins[k].x;
                if let Some((measure, _)) = asn_link_error(link_at(&fit.problem, kx)) {
                    why.push(format!("link {measure}"));
                }
                // the root bonded to ND2 from the other face than its label: an anomer flag
                if r3.check_face
                    && let Some((token, anomer)) = sequence_paths(&sequence)?.get("r")
                    && let Some((_, false)) =
                        root_face(&fit.problem, kx, &format!("{token}{anomer}"))
                {
                    why.push("anomer r (link from the other face)".to_string());
                }
            }
            if why.is_empty() || unconditional {
                let rejected = json!({
                    "loglik": comparison["fit"]["loglik"], "objective": comparison["fit"]["objective"],
                    "rmsd": comparison["rmsd"], "deposit_loglik": comparison["deposit"]["loglik"],
                });
                if fit.outcome.best != k {
                    let t = Instant::now();
                    fit.outcome.best = k;
                    assessed = assess(&fit, map, &fitter.options);
                    let c = compare(&fit, &assessed);
                    for key in [
                        "fit",
                        "density_fit",
                        "from_deposit",
                        "data_weight",
                        "ring_rmsd",
                        "rmsd",
                        "core_rmsd",
                        "per_residue_rmsd",
                    ] {
                        comparison[key] = c[key].clone();
                    }
                    let mut record = stage_record(
                        "deposited pose kept (round 3)",
                        &sequence,
                        &fit,
                        &assessed,
                        t.elapsed().as_secs_f64(),
                    );
                    record["rejected"] = rejected.clone();
                    stages.push(record);
                }
                keep_deposit = json!({"reason": reason, "kept": true, "unconditional": unconditional, "deposit_chemistry": why, "rejected": rejected});
                forced = true;
            } else {
                keep_deposit = json!({"reason": reason, "kept": false, "deposit_chemistry": why});
            }
        }
    }
    if pose_guard
        && !forced
        && rescore.is_none()
        && !fit.outcome.basins[fit.outcome.best].from_known
    {
        let loglik = |side: &Value| side["loglik"].as_f64();
        let known = fit
            .outcome
            .order
            .iter()
            .copied()
            .find(|&i| fit.outcome.basins[i].from_known);
        if let (Some(model), Some(deposit), Some(k)) = (
            loglik(&comparison["fit"]),
            loglik(&comparison["deposit"]),
            known,
        ) && model < deposit
        {
            let t = Instant::now();
            let rejected = json!({
                "loglik": model, "objective": comparison["fit"]["objective"],
                "rmsd": comparison["rmsd"], "deposit_loglik": deposit,
            });
            fit.outcome.best = k;
            assessed = assess(&fit, map, &fitter.options);
            let c = compare(&fit, &assessed);
            for key in [
                "fit",
                "density_fit",
                "from_deposit",
                "data_weight",
                "ring_rmsd",
                "rmsd",
                "core_rmsd",
                "per_residue_rmsd",
            ] {
                comparison[key] = c[key].clone();
            }
            let mut record = stage_record(
                "deposited pose kept: the map likes the other pose less than the deposit",
                &sequence,
                &fit,
                &assessed,
                t.elapsed().as_secs_f64(),
            );
            record["rejected"] = rejected.clone();
            stages.push(record);
            pose_kept = rejected;
        }
    }
    // the link at the asparagine held as a bond and an angle in a rebuild, a refit with a bent link
    // refused, a model with a bent link refined with it held (6.) and flagged (`ASN_LINK`)
    let link_fix = n_linked && opts.asn.link;
    progress("asn");
    // 3. a cis amide the fit could not turn on the deposited side chain: the side chain rebuilt
    // under the glycan, kept when the link is then trans, the glycan stays in its pose and the
    // map holds the glycan and the side chain as well as before
    let psi_of = |fit: &SiteFit| fit.outcome.basins[fit.outcome.best].pose.psi.to_degrees();
    let mut asn = Value::Null;
    if rescore.is_none() && !forced && n_linked && psi_of(&fit).abs() < 90.0 {
        let reach = opts.asn.reach;
        // the glycan moved under each rebuilt side chain before its refit (0: refitted from where it is)
        let move_glycan = opts.asn.move_glycan;
        let amide_sd = opts.asn.amide_sd;
        let n_moved = opts.asn.trials_moved;
        let apart_moved = opts.asn.apart_moved;
        // a trans link also where the residues the map supports pay for it (1; off by default)
        let force = opts.asn.force;
        let mut link_refused = 0usize;
        // the rings of a refit (`AsnRing`): those off their chair that were on it in the fit before
        let ring_rule = if link_fix {
            opts.asn.ring
        } else {
            AsnRing::Off
        };
        let mut ring_refused = 0usize;
        let ring_tokens: BTreeMap<String, String> = sequence_paths(&sequence)?
            .into_iter()
            .map(|(path, (token, anomer))| (path, format!("{token}{anomer}")))
            .collect();
        // a ring counts as off its chair here beyond ASN_RING_THETA (Cremer-Pople theta from the
        // chair, PDBWIDE_ASN_RING_THETA), stricter than the run's ring check (CHAIR_TOLERANCE 30):
        // the half-chairs and envelopes the held link left at 24-30 deg (4H5, 4E) are refused too
        let ring_theta = opts.asn.ring_theta;
        let off_chair = |f: &SiteFit| -> BTreeMap<String, f64> {
            let x = &f.outcome.basins[f.outcome.best].x;
            let atoms = KnownAtoms::of_fit(&f.problem, x, None);
            ring_tokens
                .iter()
                .filter_map(|(path, token)| {
                    atoms
                        .chair_deviation(path, token)
                        .filter(|t| *t > ring_theta)
                        .map(|t| (path.clone(), t))
                })
                .collect()
        };
        let off_before = off_chair(&fit);
        // the configuration at C1 that the link atom makes (`root_face`): a refit that bonds the
        // rebuilt ND2 to the other face of the root is not taken (PDBWIDE_ASN_FACE=0: v2asn)
        let face_rule = link_fix && opts.asn.face;
        let root_token = ring_tokens.get("r").cloned().unwrap_or_default();
        let mut face_refused = 0usize;
        // never worse than the fit on the deposited side chain: a rebuild refit may cost at most
        // ASN_NEVER_WORSE of log-likelihood and no residue in density more than DENSITY_LOSS of its
        // density (7UAP A:122, cryo-EM 2.8 A: 3.4 -> 0.8, the root's level 0.38 -> 0.01, both
        // residues out of density); PDBWIDE_ASN_NEVER_WORSE (negative: off, as v2asn)
        let nw_margin = opts.asn.never_worse.unwrap_or(-1.0);
        let mut worse_refused = 0usize;
        let at = |name: &str| atom_at(structure, &residue, name);
        let old = [at("CG"), at("OD1"), at("ND2")];
        let level = |x: &[V3]| assessed.levels.as_ref().and_then(|l| l.fraction(map, x));
        let old_level = match old {
            [Some(a), Some(b), Some(c)] => level(&[a, b, c]),
            _ => None,
        };
        let (old_psi, old_loglik, old_known) = {
            let b = &fit.outcome.basins[fit.outcome.best];
            (psi_of(&fit), b.terms.loglik, b.from_known)
        };
        let all = side_chains_under(&fit, structure, &residue, reach);
        let mut tried = Vec::new();
        let mut taken = None;
        // the best refit with a trans link that costs the residues the map supports nothing
        let mut valid = None;
        let all_moved = if move_glycan {
            side_chains_under(&fit, structure, &residue, reach.max(ASN_REACH_MOVED))
        } else {
            Vec::new()
        };
        // first with the glycan where it is; when no such refit is taken, with the glycan moved
        // under the side chain and the link held trans as stiffly as the map is then weighted
        for moved in [false, true] {
            if taken.is_some() || (moved && !move_glycan) {
                break;
            }
            let some = if moved {
                trials(&all_moved, n_moved, apart_moved)
            } else {
                trials(&all, ASN_TRIALS, ASN_APART)
            };
            for (away, side) in some {
                let Some(old_level) = old_level else {
                    break;
                };
                let t = Instant::now();
                let rebuilt = with_side_chain(&protein, &residue, &side.atoms())?;
                let x = &fit.outcome.basins[fit.outcome.best].x;
                let under;
                let mut trial = fitter.moved(&rebuilt, &side.atoms());
                if link_fix {
                    trial.options.fit.restraints.link = Some(ASN_LINK);
                }
                if ring_rule.holds() {
                    trial.options.fit.restraints.sd_ring = ASN_RING_SD;
                }
                let x = if moved {
                    trial.options.problem.amide_sd_deg = amide_sd;
                    under = moved_under(x, &fit.problem.keep, fit.problem.c1, side.c1);
                    &under
                } else {
                    x
                };
                let known = KnownAtoms::of_fit(&fit.problem, x, None);
                let (r_fit, r_assessed) = trial.fit(&sequence, Some(known))?;
                fits += 1;
                let b = &r_fit.outcome.basins[r_fit.outcome.best];
                let (psi, loglik) = (psi_of(&r_fit), b.terms.loglik);
                let new_level = level(&[side.cg, side.od1, side.nd2]);
                let trans = psi.abs() >= 90.0;
                let holds = loglik >= old_loglik - fitter.options.fit.alt_margin
                    || (old_loglik > 0.0 && loglik >= fitter.options.fit.known_share * old_loglik);
                // a side chain the map does not show has no density to keep
                let dense = new_level.is_some_and(|l| l >= DENSITY_GATE.min(old_level))
                    || (moved && old_level < DENSITY_GATE);
                // the glycan stays where the fit had it: a refit that leaves for another pose is
                // not this glycan with its side chain turned
                let stays = b.from_known;
                // or no residue the map holds is the worse for it: where the map does not
                // decide, the link is trans
                let kept = moved && assessed.supported().is_subset(&r_assessed.supported());
                let safe = kept && !loses_density(&assessed.density, &r_assessed.density);
                // and the link is a link: bond and angle at ND2 near their ideal values
                let link = asn_link_geometry(&r_fit);
                let linked = !link_fix || link_ok(link);
                // and no ring has left its chair for it (`AsnRing`)
                let off: BTreeMap<String, f64> = off_chair(&r_fit)
                    .into_iter()
                    .filter(|(p, _)| !off_before.contains_key(p))
                    .collect();
                let chairs = !ring_rule.refuses() || off.is_empty();
                let face = root_face(&r_fit.problem, &b.x, &root_token);
                let faced = !face_rule || face.is_none_or(|(_, ok)| ok);
                let linked_but_ring = linked;
                let linked = linked && chairs && faced;
                let taken_but_link = trans && dense && ((holds && stays) || safe);
                let never_worse = !link_fix
                    || nw_margin < 0.0
                    || (loglik >= old_loglik - nw_margin
                        && !loses_density(&assessed.density, &r_assessed.density));
                let accepted = taken_but_link && linked && never_worse;
                // the residues the map supports keep their density, the others may lose it
                let supported = assessed.supported();
                let held = |d: &BTreeMap<String, f64>| -> BTreeMap<String, f64> {
                    let of = |(p, l): (&String, &f64)| (p.clone(), *l);
                    d.iter()
                        .filter(|(p, _)| supported.contains(*p))
                        .map(of)
                        .collect()
                };
                // "where the map does not decide": the refit explains the map about as well as the
                // fit on the deposited side chain (`holds`); without it a refit 13 log-likelihood
                // units lower was taken at a root the support test called weak (6CHF B:297, IgG1 Fc
                // N297 at 2.4 A: the glycan 4.5 A from the deposit). PDBWIDE_ASN_CHEMISTRY_HOLDS=0: v2asn.
                let map_silent = !link_fix || holds || !opts.asn.chemistry_holds;
                let valid_but_link = trans
                    && (force
                        || (kept
                            && map_silent
                            && !loses_density(
                                &held(&assessed.density),
                                &held(&r_assessed.density),
                            )));
                let costs_nothing = valid_but_link && linked && never_worse;
                let mut record = json!({
                    "chi1": side.chi1, "chi2": side.chi2, "away": away, "psi": psi,
                    "loglik": loglik, "level": new_level, "stays": stays, "holds": holds,
                    "safe": safe, "moved": moved, "accepted": accepted,
                    "costs_nothing": costs_nothing, "kept": kept,
                    "density": r_assessed.density,
                    "seconds": t.elapsed().as_secs_f64(),
                });
                if link_fix {
                    record["link"] =
                        json!({"bond": link.0, "angle": link.1, "ok": linked_but_ring});
                    // taken (or valid) but for its link
                    if !linked_but_ring && (taken_but_link || valid_but_link) {
                        link_refused += 1;
                    }
                    if nw_margin >= 0.0 {
                        record["never_worse"] = json!(never_worse);
                        if linked && !never_worse && (taken_but_link || valid_but_link) {
                            worse_refused += 1;
                        }
                    }
                    if let Some((volume, ok)) = face.filter(|_| face_rule) {
                        // the signed volume at C1 with the rebuilt ND2, and whether it is the root's label
                        record["face"] = json!({"volume": volume, "ok": ok});
                        if linked_but_ring && chairs && !ok && (taken_but_link || valid_but_link) {
                            face_refused += 1;
                        }
                    }
                    if ring_rule != AsnRing::Off {
                        // rings off their chair in the refit (theta, deg) that the fit before had on it
                        record["rings_off"] = json!(off);
                        if linked_but_ring && !chairs && (taken_but_link || valid_but_link) {
                            ring_refused += 1;
                        }
                    }
                }
                tried.push(record);
                let options = trial.options.clone();
                let seconds = t.elapsed().as_secs_f64();
                let found = (
                    side, rebuilt, r_fit, r_assessed, new_level, options, seconds,
                );
                if accepted {
                    taken = Some(found);
                    break;
                }
                if costs_nothing && valid.as_ref().is_none_or(|(l, _)| loglik > *l) {
                    valid = Some((loglik, found));
                }
            }
        }
        // where the map does not decide, the chemistry does: no refit was taken on the map's
        // account, so the one with a trans link that the supported residues do not pay for is
        let chemistry = taken.is_none() && valid.is_some();
        let taken = taken.or(valid.map(|(_, found)| found));
        if let Some((_, _, r_fit, r_assessed, _, _, seconds)) = &taken {
            stages.push(stage_record(
                "asparagine side chain rebuilt",
                &sequence,
                r_fit,
                r_assessed,
                *seconds,
            ));
        }
        let chi = match (at("N"), at("CA"), at("CB"), old) {
            (Some(n), Some(ca), Some(cb), [Some(cg), Some(od1), _]) => Some([
                dihedral(n, ca, cb, cg).to_degrees(),
                dihedral(ca, cb, cg, od1).to_degrees(),
            ]),
            _ => None,
        };
        asn = json!({
            "rebuilt": taken.is_some(), "candidates": all.len(), "tried": tried,
            "candidates_moved": all_moved.len(), "chemistry": chemistry,
            "chi_deposit": chi, "psi_deposit_side_chain": old_psi,
            "loglik_deposit_side_chain": old_loglik, "level_deposit_side_chain": old_level,
        });
        if link_fix {
            // the trials refused for their link alone
            asn["link_refused"] = json!(link_refused);
            if ring_rule != AsnRing::Off {
                // the rule on the rings, and the trials refused for a ring alone
                asn["ring_rule"] = json!(ring_rule.name());
                asn["ring_refused"] = json!(ring_refused);
            }
            if face_rule {
                // the trials refused for the configuration at C1 alone
                asn["face_refused"] = json!(face_refused);
            }
            if nw_margin >= 0.0 {
                // the trials refused because the map liked them less than the deposited side chain's fit
                asn["worse_refused"] = json!(worse_refused);
            }
        }
        if let Some((side, rebuilt, r_fit, r_assessed, new_level, options, _)) = taken {
            rebuilt_protein = rebuilt;
            fitter = fitter.moved(&rebuilt_protein, &side.atoms());
            fitter.options = options;
            (fit, assessed) = (r_fit, r_assessed);
            let c = compare(&fit, &assessed);
            for k in [
                "fit",
                "density_fit",
                "rmsd",
                "core_rmsd",
                "per_residue_rmsd",
            ] {
                comparison[k] = c[k].clone();
            }
            comparison["from_deposit"] = json!(old_known && c["from_deposit"] == true);
            asn["chi"] = json!([side.chi1, side.chi2]);
            asn["psi"] = json!(psi_of(&fit));
            asn["loglik"] = json!(fit.outcome.basins[fit.outcome.best].terms.loglik);
            asn["level"] = json!(new_level);
            asn["shift"] = json!(old[2].map(|x| distance(x, side.nd2)));
            asn["atoms"] = json!({"CG": side.cg, "OD1": side.od1, "ND2": side.nd2});
        }
    }
    progress("placement");
    // 4. the residues the map does not hold, placed by GlycoFlow on the ones it does: where the
    // map is silent the deposited pose is no evidence, so the model takes the conformation the
    // glycan has there, when that is clearly the more usual one and costs the residues in density
    // nothing
    let mut replaced: Vec<String> = Vec::new();
    let free: BTreeSet<String> = assessed
        .density
        .keys()
        .filter(|path| {
            let below = format!("{path}/");
            !assessed
                .density
                .iter()
                .any(|(q, &level)| level >= DENSITY_GATE && (q == *path || q.starts_with(&below)))
        })
        .cloned()
        .collect();
    let held: BTreeSet<String> = deposit_paths.difference(&free).cloned().collect();
    if rescore.is_none() && !forced && !free.is_empty() && held.contains("r") {
        let x = &fit.outcome.basins[fit.outcome.best].x;
        let known = KnownAtoms::of_fit(&fit.problem, x, Some(&held));
        let t = Instant::now();
        let (f_fit, f_assessed) = fitter.fit(&sequence, Some(known))?;
        fits += 1;
        // clearly the better conformation, and no worse a model on the whole
        let terms = |fit: &SiteFit| fit.outcome.basins[fit.outcome.best].terms;
        let (old, new) = (terms(&fit), terms(&f_fit));
        let taken = new.e_prior < old.e_prior - fitter.options.fit.alt_margin
            && new.total < old.total
            && assessed.supported().is_subset(&f_assessed.supported())
            && !loses_density(&assessed.density, &f_assessed.density);
        let mut record = stage_record(
            "residues without density placed by GlycoFlow",
            &sequence,
            &f_fit,
            &f_assessed,
            t.elapsed().as_secs_f64(),
        );
        record["free"] = json!(free);
        record["prior"] = json!([old.e_prior, new.e_prior]);
        record["taken"] = json!(taken);
        stages.push(record);
        if taken {
            (fit, assessed) = (f_fit, f_assessed);
            let c = compare(&fit, &assessed);
            for k in [
                "fit",
                "density_fit",
                "rmsd",
                "core_rmsd",
                "per_residue_rmsd",
            ] {
                comparison[k] = c[k].clone();
            }
            // the residues in density are where the first fit had them
            comparison["from_deposit"] =
                json!(comparison["from_deposit"] == true && c["from_deposit"] == true);
            replaced = free.into_iter().collect();
        }
    }
    progress("growth");
    // 5. growth along the glycans of the expression system, one layer of residues at a time
    let mut tree = deposit_paths.clone();
    let mut tried: BTreeSet<(String, String)> = BTreeSet::new();
    let mut added: Vec<String> = Vec::new();
    // an extension to a target may need more layers than the glycans of the expression system
    let limit =
        fits + if extend_to.is_some() {
            3 * MAX_FITS
        } else {
            MAX_FITS
        } - 1;
    while rescore.is_none() && !forced && fits < limit {
        let built = assessed.supported();
        let mut next = None;
        for (glycan, s) in growth {
            if !contains_tree(s, &sequence)? {
                continue;
            }
            let frontier: Vec<(String, String)> = sequence_paths(s)?
                .into_iter()
                .map(|(path, (token, anomer))| (path, format!("{token}{anomer}")))
                .filter(|(path, _)| {
                    !tree.contains(path) && parent(path).is_some_and(|q| built.contains(q))
                })
                // round-3 rule: a residue the landscape puts outside the region of its linkage is not grown
                .filter(|(path, _)| !opts.round3.grow_veto.iter().any(|v| v == path))
                .filter(|key| !tried.contains(key))
                .collect();
            if !frontier.is_empty() {
                next = Some((*glycan, *s, frontier));
                break;
            }
        }
        let Some((glycan, s, frontier)) = next else {
            break;
        };
        let mut keep = tree.clone();
        keep.extend(frontier.iter().map(|(p, _)| p.clone()));
        let (grown, _) = pruned_sequence(s, &keep)?;
        let x = &fit.outcome.basins[fit.outcome.best].x;
        let known = KnownAtoms::of_fit(&fit.problem, x, None);
        let t = Instant::now();
        let (g_fit, g_assessed) = fitter.fit(&grown, Some(known))?;
        fits += 1;
        // an added residue needs its own support and that of the residue it is linked to, and
        // the layer is refused when a residue the map supported loses its support to it, or a
        // residue in density a good part of its density
        let g_supported = g_assessed.supported();
        let costs =
            !built.is_subset(&g_supported) || loses_density(&assessed.density, &g_assessed.density);
        let accepted: Vec<String> = frontier
            .iter()
            .map(|(p, _)| p.clone())
            .filter(|p| {
                !costs
                    && g_supported.contains(p)
                    && parent(p).is_some_and(|q| g_supported.contains(q))
            })
            .collect();
        let mut record = stage_record(
            &format!("grow ({glycan})"),
            &grown,
            &g_fit,
            &g_assessed,
            t.elapsed().as_secs_f64(),
        );
        record["tried"] = json!(frontier);
        record["accepted"] = json!(accepted);
        record["costs"] = json!(costs);
        stages.push(record);
        tried.extend(frontier.iter().cloned());
        if accepted.is_empty() {
            continue;
        }
        if accepted.len() == frontier.len() {
            tree.extend(accepted.iter().cloned());
            added.extend(accepted.iter().cloned());
            (fit, assessed, sequence) = (g_fit, g_assessed, grown);
            continue;
        }
        // some of the layer was refused: the model is the fit of the accepted tree alone, when
        // that fit keeps the support of the accepted residues and of those before them
        let mut wider = tree.clone();
        wider.extend(accepted.iter().cloned());
        let (kept, _) = pruned_sequence(s, &wider)?;
        let gx = &g_fit.outcome.basins[g_fit.outcome.best].x;
        let known = KnownAtoms::of_fit(&g_fit.problem, gx, Some(&wider));
        let t = Instant::now();
        let (k_fit, k_assessed) = fitter.fit(&kept, Some(known))?;
        fits += 1;
        let k_supported = k_assessed.supported();
        let holds = built.is_subset(&k_supported)
            && accepted.iter().all(|p| k_supported.contains(p))
            && !loses_density(&assessed.density, &k_assessed.density);
        let mut record = stage_record(
            "refit of the accepted residues",
            &kept,
            &k_fit,
            &k_assessed,
            t.elapsed().as_secs_f64(),
        );
        record["kept"] = json!(holds);
        stages.push(record);
        if holds {
            tree = wider;
            added.extend(accepted.iter().cloned());
            (fit, assessed, sequence) = (k_fit, k_assessed, kept);
        }
    }
    progress("link");
    // 6. at the other anchors: a bond or an angle at the link atom the fits left off the model's
    // tolerance (`MODEL_LINK_ANGLE_TOLERANCE`, `LINK_BOND_TOLERANCE`): the model refined once more
    // with the link held (`ASN_LINK`'s weights about the anchor's values), at weight 1, and taken when
    // its link is then within; still outside, it is flagged below (C1 out of the Trp plane is not
    // this refinement's to mend). Before the deposit floor, which then weighs the model as taken.
    let mut held_polish = Value::Null;
    // the model before step 6, for the deposit floor (below)
    let mut before_held = None;
    if !n_linked && rescore.is_none() && !forced && opts.link.steps > 0 {
        let tolerance = opts.link.model_angle_tolerance;
        let best = fit.outcome.best;
        let b = &fit.outcome.basins[best];
        if let Some((measure, value)) =
            model_link_error_within(&fit, &b.x, tolerance).filter(|(m, _)| *m != "plane")
        {
            let t = Instant::now();
            let steps = opts.link.steps;
            let mut restraints = fitter.options.fit.restraints;
            restraints.link = Some(ASN_LINK);
            let lr = fitter.options.fit.cartesian_lr;
            let c = cartesian_refine(&fit.problem, &b.x, b.template, steps, lr, &restraints);
            let after = model_link_error_within(&fit, &c.x, tolerance);
            let kept = after.is_none();
            held_polish = json!({
                "error": {"measure": measure, "value": value}, "steps": steps, "held": true,
                "tolerance": tolerance,
                "loglik_before": b.terms.loglik, "loglik_after": c.terms.loglik,
                "error_after": after.map(|(m, v)| json!({"measure": m, "value": v})),
                "kept": kept,
            });
            if kept {
                before_held = Some(fit.outcome.basins[best].clone());
                let p = &fit.problem;
                let pose = pose_from_atoms(p, |i| Some(c.x[i]), &fit.outcome.basins[best].pose);
                let basin = &mut fit.outcome.basins[best];
                basin.pose = pose;
                basin.x = c.x;
                basin.terms = c.terms;
                basin.e_restraint = c.e_restraint;
                let was = assessed.supported();
                assessed = assess(&fit, map, &fitter.options);
                let now = assessed.supported();
                let lost: Vec<&String> = was.difference(&now).collect();
                held_polish["supported_lost"] = json!(lost);
                let c = compare(&fit, &assessed);
                for k in [
                    "fit",
                    "density_fit",
                    "rmsd",
                    "core_rmsd",
                    "per_residue_rmsd",
                ] {
                    comparison[k] = c[k].clone();
                }
                comparison["from_deposit"] =
                    json!(comparison["from_deposit"] == true && c["from_deposit"] == true);
                stages.push(stage_record(
                    "link refined with the link held",
                    &sequence,
                    &fit,
                    &assessed,
                    t.elapsed().as_secs_f64(),
                ));
            }
        }
    }
    // 6. a link at the asparagine the fits left outside its range (`ASN_LINK_BOND`,
    // `ASN_LINK_ANGLE`): the model refined once more with the link held (`ASN_LINK`), at weight
    // 1, and taken when its link is then within; still outside, it is flagged below
    let mut asn_link_polish = Value::Null;
    let asn_link_steps = opts.link.steps;
    // the deposit's link: its root's C1 on the deposited side chain
    let deposit_link = {
        let at = |name: &str| atom_at(structure, &residue, name);
        let c1 = deposited_atoms.get(&("r".to_string(), "C1".to_string()));
        match (at("CG"), at("ND2"), c1) {
            (Some(cg), Some(nd2), Some(c1)) => Some(link_of(cg, nd2, *c1)),
            _ => None,
        }
    };
    // the label of the root, for the configuration at C1 (`root_face`)
    let root_label: String = sequence_paths(&sequence)?
        .get("r")
        .map(|(token, anomer)| format!("{token}{anomer}"))
        .unwrap_or_default();
    let face_check = link_fix && opts.asn.face;
    let face_ok = |p: &SiteProblem, x: &[V3]| {
        !face_check || root_face(p, x, &root_label).is_none_or(|(_, ok)| ok)
    };
    if link_fix && rescore.is_none() && !forced && asn_link_steps > 0 {
        let link = asn_link_geometry(&fit);
        if let Some((measure, value)) = asn_link_error(link) {
            let t = Instant::now();
            let best = fit.outcome.best;
            let b = &fit.outcome.basins[best];
            let mut restraints = fitter.options.fit.restraints;
            restraints.link = Some(ASN_LINK);
            let lr = fitter.options.fit.cartesian_lr;
            let mut c = cartesian_refine(
                &fit.problem,
                &b.x,
                b.template,
                asn_link_steps,
                lr,
                &restraints,
            );
            let mut after = link_at(&fit.problem, &c.x);
            let mut kept = link_ok(after) && face_ok(&fit.problem, &c.x);
            asn_link_polish = json!({
                "error": {"measure": measure, "value": value}, "steps": asn_link_steps,
                "bond_before": link.0, "angle_before": link.1,
                "bond_after": after.0, "angle_after": after.1,
                "loglik_before": b.terms.loglik, "loglik_after": c.terms.loglik,
                "kept": kept,
            });
            // the same refinement from the deposited coordinates, where the deposit's own link
            // (on the deposited side chain) is within the range: refined from a model whose link
            // is far off, the held link can swing the glycan off a deposit that had it right (v2asn:
            // 190 sites with a valid deposit link ended more than 2 log-likelihood units below the
            // deposit, a single GlcNAc 2.3 A from it). Taken when the map likes it better.
            let rebuilt_now = asn["rebuilt"] == true;
            let deposit_ok = deposit_link.is_some_and(link_ok);
            if !rebuilt_now && deposit_ok && opts.link.from_deposit {
                let p = &fit.problem;
                // the deposit as the first fit started from it: a residue with a corrected anomer or
                // linkage, or with a distorted ring, takes only its place from its atoms (its ring the
                // template's chair), and a cis N-acetyl group is left out
                let start = KnownAtoms {
                    atoms: deposited_atoms.clone(),
                    rigid: corrected
                        .changed
                        .iter()
                        .map(|c| c.0.clone())
                        .chain(corrected.relinked.iter().map(|c| c.1.clone()))
                        .collect(),
                }
                .without(&errors)
                .on(p);
                let pose = pose_from_atoms(p, |i| start.x[i], &b.pose);
                let x0 = hybrid(p, &p.place(&pose), &start);
                // the refinement from the deposit, and the deposit itself with its covalent geometry
                // and the link repaired in place (every deposited atom held at 0.1 A): at weight 1 the
                // refinement can leave a deposit the map holds for a conformation the prior prefers
                // (3ZNL D:154, X-ray 2.5 A: log-likelihood 19.0 deposit, 7.9 refined from it)
                let d = cartesian_refine(p, &x0, pose.template, asn_link_steps, lr, &restraints);
                let sd: Vec<f64> = start
                    .exact
                    .iter()
                    .map(|&e| if e { 0.1 } else { f64::INFINITY })
                    .collect();
                let xr = Restraints::new(p, pose.template, &restraints).regularise(
                    &x0,
                    &vec![true; x0.len()],
                    &sd,
                );
                let r = cartesian_refine(p, &xr, pose.template, 0, lr, &restraints);
                let mut record = |label: &str, f: &crate::cartesian::CartesianFit| {
                    let l = link_at(p, &f.x);
                    asn_link_polish[label] = json!({
                        "bond_after": l.0, "angle_after": l.1, "loglik_after": f.terms.loglik,
                        "objective_after": f.terms.total, "restraint_after": f.e_restraint,
                        "taken": false,
                    });
                    l
                };
                let d_after = record("from_deposit", &d);
                let r_after = record("deposit_regularised", &r);
                // the deposit's candidates in the model's place where the map likes them better
                // (the runner's rule between a pose from the deposit and another: known_guard 0)
                // and none of them brings back an error of the deposit's geometry (a ring off its
                // chair, a cis N-acetyl group) that the model does not have
                let tokens: BTreeMap<String, String> = sequence_paths(&sequence)?
                    .into_iter()
                    .map(|(path, (token, anomer))| (path, format!("{token}{anomer}")))
                    .collect();
                let faults = |x: &[V3]| -> BTreeSet<String> {
                    geometry_errors(&KnownAtoms::of_fit(p, x, None), &tokens)
                        .into_iter()
                        .map(|(path, e)| match e {
                            GeometryError::Ring(_) => format!("ring {path}"),
                            GeometryError::Acetyl(_) => format!("acetyl {path}"),
                        })
                        .collect()
                };
                let model_faults = faults(&c.x);
                // nor costs the objective more than alt_margin: the regularised deposit is not refined
                // against the contacts, and a small gain in the map is no reason to take a clash (7V82
                // A:122: log-likelihood +0.1, objective 5.9 -> 315)
                let (model_total, margin) = (c.terms.total, fitter.options.fit.alt_margin);
                let mut best: Option<(&str, (f64, f64))> = None;
                let mut best_loglik = if kept {
                    c.terms.loglik
                } else {
                    f64::NEG_INFINITY
                };
                for (label, f, l) in [
                    ("from_deposit", &d, d_after),
                    ("deposit_regularised", &r, r_after),
                ] {
                    let new_faults: Vec<String> =
                        faults(&f.x).difference(&model_faults).cloned().collect();
                    if !new_faults.is_empty() {
                        asn_link_polish[label]["errors"] = json!(new_faults);
                        continue;
                    }
                    if link_ok(l)
                        && face_ok(p, &f.x)
                        && f.terms.loglik > best_loglik
                        && f.terms.total <= model_total + margin
                    {
                        best_loglik = f.terms.loglik;
                        best = Some((label, l));
                    }
                }
                if let Some((label, l)) = best {
                    c = if label == "from_deposit" { d } else { r };
                    after = l;
                    kept = true;
                    asn_link_polish[label]["taken"] = json!(true);
                    asn_link_polish["bond_after"] = json!(after.0);
                    asn_link_polish["angle_after"] = json!(after.1);
                    asn_link_polish["loglik_after"] = json!(c.terms.loglik);
                    asn_link_polish["kept"] = json!(true);
                    asn_link_polish["taken"] = json!(label);
                }
            }
            if kept {
                let p = &fit.problem;
                let pose = pose_from_atoms(p, |i| Some(c.x[i]), &fit.outcome.basins[best].pose);
                let basin = &mut fit.outcome.basins[best];
                basin.pose = pose;
                basin.x = c.x;
                basin.terms = c.terms;
                basin.e_restraint = c.e_restraint;
                let was = assessed.supported();
                assessed = assess(&fit, map, &fitter.options);
                // residues the map supported before and no longer does
                let now = assessed.supported();
                let lost: Vec<&String> = was.difference(&now).collect();
                asn_link_polish["supported_lost"] = json!(lost);
                let c = compare(&fit, &assessed);
                for k in [
                    "fit",
                    "density_fit",
                    "rmsd",
                    "core_rmsd",
                    "per_residue_rmsd",
                ] {
                    comparison[k] = c[k].clone();
                }
                comparison["from_deposit"] =
                    json!(comparison["from_deposit"] == true && c["from_deposit"] == true);
                stages.push(stage_record(
                    "link at the asparagine refined",
                    &sequence,
                    &fit,
                    &assessed,
                    t.elapsed().as_secs_f64(),
                ));
            }
        }
    }
    // rescore: the final model on the tree of the first pass, with its residue names
    let mut missing_atoms = 0;
    if let Some(r) = rescore {
        let grown = r.first["sequence"]
            .as_str()
            .ok_or("first pass without a sequence")?;
        if grown != sequence {
            (fit, assessed) = fitter.place(grown, r)?;
            sequence = grown.to_string();
        }
        if json!(fit.naming) != r.report["fit"]["naming"] {
            return Err("final model: not the residues of the first pass".into());
        }
        let p = &fit.problem;
        let given = KnownAtoms {
            atoms: r.atoms.clone(),
            rigid: BTreeSet::new(),
        }
        .on(p)
        .x;
        for n in &fit.naming {
            if r.ccd.get(&n.path) != Some(&n.ccd) {
                return Err(format!("final model: {} is not {}", n.path, n.ccd).into());
            }
            let atoms = |known: bool| {
                (0..p.n_atoms)
                    .filter(|&i| p.keep[i] && p.glycan.res_paths[i] == n.path)
                    .filter(|&i| given[i].is_some() == known)
                    .count()
            };
            // fewer atoms do not place a residue (`known::hybrid`)
            if atoms(true) < 4 {
                return Err(format!("final model: {} has {} atoms", n.path, atoms(true)).into());
            }
            missing_atoms += atoms(false);
        }
    }
    // the model never scores below the deposit on the same map and objective (on for the anchors
    // other than Asn; PDBWIDE_DEPOSIT_FLOOR=0|1 switches it): otherwise the deposited coordinates are
    // the model. A grown glycan is not compared with the deposit (it holds more residues). Not in
    // the rescore of a final model (PDBWIDE_DEPOSIT_FLOOR_FINAL=1 switches it on there): the stage
    // that made it has compared it with the deposit refined the same way, on the same data (the
    // X-ray stage: both through one servalcat run, per-site density correlation, R-free), and a
    // model refined against the diffraction data and the deposit, which was too, differ on the
    // omit map by about the noise (on 16 tuning sites the floor would have taken the raw deposit
    // back at 9, by 0.1 to 2.4 units).
    let floor = if rescore.is_some() {
        opts.floor.final_model
    } else {
        opts.floor.enabled.unwrap_or(!n_linked)
    };
    let mut deposit_kept = Value::Null;
    // the chemistry the floor weighs, of the deposit and of the model: within the tolerance a
    // model that mends the deposit's errors and makes none is not given up for the deposit
    // (PDBWIDE_FLOOR_TOLERANCE=0: the strict floor of the first run of these sites)
    let mut floor_record = Value::Null;
    // a chosen glycan that is not the deposit's tree is not compared with the deposit
    let same_tree = sequence_override.as_ref().is_none_or(|c| {
        contains_tree(c, &deposited_sequence).unwrap_or(false)
            && contains_tree(&deposited_sequence, c).unwrap_or(false)
    });
    if floor && added.is_empty() && same_tree {
        let now = compare(&fit, &assessed);
        let objective = |side: &Value| side["objective"].as_f64();
        let anchor = crate::anchor::anchor(&site_residue);
        let deposit_link = anchor.and_then(|a| {
            let carbon = anomeric_carbon(deposit_tokens.get("r").map_or("", String::as_str));
            let c1 = deposited_atoms
                .get(&("r".to_string(), carbon.to_string()))
                .copied();
            let (b, l) = (
                atom_at(structure, &residue, a.atoms[1]),
                atom_at(structure, &residue, a.atoms[2]),
            );
            let psi = comparison["psi_n_deposit"].as_f64()?;
            let (bond, angle) = link_geometry(b, l, c1);
            link_error(a, psi, bond, angle).filter(|_| !n_linked)
        });
        let mut deposit_chemistry = chemistry_errors(&errors, deposit_link);
        deposit_chemistry.extend(mismatched.iter().map(|p| format!("anomer {p}")));
        let model_tokens: BTreeMap<String, String> = sequence_paths(&sequence)?
            .into_iter()
            .map(|(path, (token, anomer))| (path, format!("{token}{anomer}")))
            .collect();
        let b = &fit.outcome.basins[fit.outcome.best];
        let model_chemistry = chemistry_errors(
            &geometry_errors(&KnownAtoms::of_fit(&fit.problem, &b.x, None), &model_tokens),
            model_link_error(&fit, &b.x),
        );
        if let (Some(model), Some(deposit)) =
            (objective(&now["fit"]), objective(&comparison["deposit"]))
        {
            let mends = !deposit_chemistry.is_empty() && model_chemistry.is_empty();
            let keep_fit = model <= deposit || (mends && model - deposit <= tolerance);
            floor_record = json!({
                "margin": model - deposit, "tolerance": tolerance,
                "deposit_chemistry": deposit_chemistry, "model_chemistry": model_chemistry,
                "kept": if keep_fit { "fit" } else { "deposit" },
                "tie_break": keep_fit && model > deposit,
            });
        }
        // step 6 does not hand a site to a deposit with a chemistry error of its own (its link off
        // the model's tolerance, a ring, an N-acetyl group or an anomer the floor weighs) when the fit
        // before step 6 would have been kept: that fit is the model, its link flagged
        let deposit_link_off = anchor
            .and_then(|a| {
                let carbon = anomeric_carbon(deposit_tokens.get("r").map_or("", String::as_str));
                let c1 = deposited_atoms
                    .get(&("r".to_string(), carbon.to_string()))
                    .copied();
                let (b, l) = (
                    atom_at(structure, &residue, a.atoms[1]),
                    atom_at(structure, &residue, a.atoms[2]),
                );
                let psi = comparison["psi_n_deposit"].as_f64()?;
                let (bond, angle) = link_geometry(b, l, c1);
                link_error_within(a, psi, bond, angle, opts.link.model_angle_tolerance)
            })
            .is_some();
        if floor_record["kept"] == "deposit"
            && (deposit_link_off || !deposit_chemistry.is_empty())
            && !n_linked
            && let (Some(before), Some(deposit)) =
                (before_held.take(), objective(&comparison["deposit"]))
        {
            {
                let best = fit.outcome.best;
                let held = std::mem::replace(&mut fit.outcome.basins[best], before);
                let a2 = assess(&fit, map, &fitter.options);
                let now2 = compare(&fit, &a2);
                let b2 = &fit.outcome.basins[best];
                let model_chemistry2 = chemistry_errors(
                    &geometry_errors(
                        &KnownAtoms::of_fit(&fit.problem, &b2.x, None),
                        &model_tokens,
                    ),
                    model_link_error(&fit, &b2.x),
                );
                let keep_before = objective(&now2["fit"]).is_some_and(|m2| {
                    let mends2 = !deposit_chemistry.is_empty() && model_chemistry2.is_empty();
                    m2 <= deposit || (mends2 && m2 - deposit <= tolerance)
                });
                if keep_before {
                    let m2 = objective(&now2["fit"]).unwrap_or(f64::NAN);
                    assessed = a2;
                    for k in [
                        "fit",
                        "density_fit",
                        "rmsd",
                        "core_rmsd",
                        "per_residue_rmsd",
                    ] {
                        comparison[k] = now2[k].clone();
                    }
                    held_polish["kept"] = json!(false);
                    held_polish["reverted"] = json!(
                        "the deposit floor kept the deposit, which has a chemistry error of its own, over the held fit; the fit before is kept"
                    );
                    floor_record = json!({
                        "margin": m2 - deposit, "tolerance": tolerance,
                        "deposit_chemistry": deposit_chemistry, "model_chemistry": model_chemistry2,
                        "kept": "fit", "tie_break": m2 > deposit, "held_reverted": true,
                        "margin_held": floor_record["margin"].clone(),
                    });
                } else {
                    fit.outcome.basins[best] = held;
                }
            }
        }
        if let (Some(model), Some(deposit)) =
            (objective(&now["fit"]), objective(&comparison["deposit"]))
            && floor_record["kept"] == "deposit"
        {
            let t = Instant::now();
            let (d_fit, d_assessed) = fitter.place_atoms(&sequence, &deposited_atoms, None)?;
            let mut record = stage_record(
                "deposit kept: the model scored below it",
                &sequence,
                &d_fit,
                &d_assessed,
                t.elapsed().as_secs_f64(),
            );
            record["rejected"] =
                json!({"objective": model, "loglik": now["fit"]["loglik"], "rmsd": now["rmsd"]});
            stages.push(record);
            deposit_kept = json!({
                "stage": if rescore.is_some() { "final" } else { "first pass" },
                "model_objective": model, "deposit_objective": deposit,
                "model_loglik": now["fit"]["loglik"], "deposit_loglik": comparison["deposit"]["loglik"],
                "model_rmsd": now["rmsd"], "model_from_deposit": now["from_deposit"],
            });
            (fit, assessed) = (d_fit, d_assessed);
            let c = compare(&fit, &assessed);
            comparison["fit_rejected"] = now["fit"].clone();
            for k in [
                "fit",
                "density_fit",
                "rmsd",
                "core_rmsd",
                "per_residue_rmsd",
                "data_weight",
                "ring_rmsd",
            ] {
                comparison[k] = c[k].clone();
            }
            comparison["from_deposit"] = json!(true);
        }
    }
    progress("done");
    let fit_seconds = t0.elapsed().as_secs_f64();
    // the model: every deposited residue, and the added ones
    let best = &fit.outcome.basins[fit.outcome.best];
    let tokens: BTreeMap<String, String> = sequence_paths(&sequence)?
        .into_iter()
        .map(|(path, (token, anomer))| (path, format!("{token}{anomer}")))
        .collect();
    let changed: BTreeSet<&str> = corrected
        .changed
        .iter()
        .map(|c| c.0.as_str())
        .chain(corrected.relinked.iter().map(|c| c.1.as_str()))
        .collect();
    let away = from_deposit(&fit, &best.x);
    // rescore: the residues the first pass built
    let supported: BTreeSet<String> = match rescore {
        Some(r) => r.list("built").into_iter().collect(),
        None => assessed.supported(),
    };
    // errors of the deposited geometry, with the same measure on the model
    let model_atoms = KnownAtoms::of_fit(&fit.problem, &best.x, None);
    let mut deposit_errors: Vec<Value> = errors
        .iter()
        .map(|(path, error)| match error {
            GeometryError::Acetyl(t) => json!({
                "path": path, "kind": "acetyl", "deposit": t,
                "fit": model_atoms.acetyl_torsion(path),
            }),
            GeometryError::Ring(t) => json!({
                "path": path, "kind": "ring", "deposit": t,
                "fit": model_atoms.chair_deviation(path, &deposit_tokens[path]),
            }),
        })
        .collect();
    // the same errors in the model itself: none is the aim
    let mut fit_errors: Vec<Value> = geometry_errors(&model_atoms, &tokens)
        .iter()
        .map(|(path, error)| match error {
            GeometryError::Acetyl(t) => json!({"path": path, "kind": "acetyl", "fit": t}),
            GeometryError::Ring(t) => json!({"path": path, "kind": "ring", "fit": t}),
        })
        .collect();
    // a core residue on another position of its parent than in any N-glycan, now where they
    // have it; and what of the core no known N-glycan has and the correction had to leave
    let position = |path: &str| path.rsplit('/').next().and_then(|p| p.parse::<u32>().ok());
    for (from, to, residue) in &corrected.relinked {
        deposit_errors.push(json!({
            "path": to, "kind": "linkage", "residue": residue,
            "deposit": position(from), "fit": position(to),
        }));
    }
    if n_glycan && sequence_override.is_none() {
        for (path, fault) in core_faults(&corrected.sequence, host)? {
            let kind = match fault {
                CoreFault::Linkage => "linkage",
                CoreFault::Residue => "residue",
            };
            let residue = tokens.get(&path);
            deposit_errors.push(json!({
                "path": path, "kind": kind, "residue": residue,
                "deposit": position(&path), "fit": position(&path),
            }));
            fit_errors.push(json!({
                "path": path, "kind": kind, "residue": residue, "fit": position(&path),
            }));
        }
    }
    // a cis amide between the site and the glycan (CB-CG-ND2-C1 is 180 deg in N-glycans)
    if let Some(psi) = comparison["psi_n_deposit"]
        .as_f64()
        .filter(|p| n_linked && p.abs() < 90.0)
    {
        deposit_errors.push(json!({
            "path": "r", "kind": "link", "deposit": psi, "fit": best.pose.psi.to_degrees(),
        }));
    }
    // which the fit cannot mend when the side chain of the asparagine itself is misplaced
    let psi = best.pose.psi.to_degrees();
    if n_linked && psi.abs() < 90.0 {
        fit_errors.push(json!({"path": "r", "kind": "link", "fit": psi}));
    }
    // the link of the other anchors, in the deposit and in the model: C1 out of the Trp indole
    // plane; a bond or an angle at the link atom far from the anchor's
    let mut link = Value::Null;
    if let (false, Some(anchor)) = (n_linked, crate::anchor::anchor(&site_residue)) {
        let carbon = anomeric_carbon(tokens.get("r").map_or("", String::as_str));
        let key = ("r".to_string(), carbon.to_string());
        let b = atom_at(structure, &residue, anchor.atoms[1]);
        let at_link = atom_at(structure, &residue, anchor.atoms[2]);
        let (bond_d, angle_d) = link_geometry(b, at_link, deposited_atoms.get(&key).copied());
        let (bond_f, angle_f) = link_geometry(b, at_link, model_atoms.atoms.get(&key).copied());
        let psi_d = comparison["psi_n_deposit"].as_f64();
        let measured =
            |measure: &str, psi: f64, bond: Option<f64>, angle: Option<f64>| match measure {
                "plane" => off_plane(anchor, psi),
                "bond" => bond,
                _ => angle,
            };
        if let Some((measure, value)) = psi_d.and_then(|p| link_error(anchor, p, bond_d, angle_d)) {
            deposit_errors.push(json!({
                "path": "r", "kind": "link", "measure": measure, "deposit": value,
                "fit": measured(measure, psi, bond_f, angle_f),
            }));
        }
        let tolerance = opts.link.model_angle_tolerance;
        if let Some((measure, value)) = link_error_within(anchor, psi, bond_f, angle_f, tolerance) {
            fit_errors.push(json!({"path": "r", "kind": "link", "measure": measure, "fit": value}));
        }
        // an anomer label the deposit's geometry contradicts: the model's anomer (the label's, or
        // the other one where the map chose it or the deposit was kept) agrees with its geometry
        let deposited_tokens: BTreeMap<String, String> = sequence_paths(&deposited_sequence)?
            .into_iter()
            .map(|(path, (token, anomer))| (path, format!("{token}{anomer}")))
            .collect();
        for path in &mismatched {
            deposit_errors.push(json!({
                "path": path, "kind": "anomer", "residue": deposited_tokens.get(path),
                "deposit": deposited_tokens.get(path), "fit": tokens.get(path),
            }));
            // the deposit kept with the label its coordinates contradict: the contradiction stays
            if !deposit_kept.is_null() && tokens.get(path) == deposited_tokens.get(path) {
                fit_errors.push(json!({"path": path, "kind": "anomer", "fit": tokens.get(path)}));
            }
        }
        link = json!({
            "anchor": anchor.residue, "linkage": anchor.linkage, "atoms": anchor.atoms,
            "anomeric": carbon, "ideal": {"bond": anchor.bond, "angle": anchor.angle},
            // the model's check (the deposit's: LINK_BOND_TOLERANCE, LINK_ANGLE_TOLERANCE)
            "range": {"bond": [anchor.bond - LINK_BOND_TOLERANCE, anchor.bond + LINK_BOND_TOLERANCE],
                      "angle": [anchor.angle - tolerance, anchor.angle + tolerance]},
            "deposit_tolerance": {"bond": LINK_BOND_TOLERANCE, "angle": LINK_ANGLE_TOLERANCE},
            "psi_deposit": psi_d, "psi": psi,
            "bond_deposit": bond_d, "bond": bond_f, "angle_deposit": angle_d, "angle": angle_f,
        });
    }
    // the bond and the angle of the link at the asparagine (`ASN_LINK_BOND`, `ASN_LINK_ANGLE`),
    // of the model and of the deposit
    if link_fix {
        let model = link_at(&fit.problem, &best.x);
        if let Some((measure, value)) = asn_link_error(model) {
            fit_errors.push(json!({"path": "r", "kind": "link", "measure": measure, "fit": value}));
        }
        // the configuration at C1 that ND2 makes, against the root's label: an error of kind anomer
        // (`measure` link, `fit` the configuration the coordinates have), as at the other anchors
        if let Some((volume, false)) = root_face(&fit.problem, &best.x, &root_label) {
            let other = if root_label.ends_with('b') { "a" } else { "b" };
            fit_errors.push(json!({"path": "r", "kind": "anomer", "measure": "link", "fit": other, "volume": volume}));
        }
        let deposit = deposit_link;
        link = json!({
            "anchor": "ASN", "atoms": ["CB", "CG", "ND2"], "anomeric": "C1",
            "ideal": {"bond": fit.problem.bond, "angle": fit.problem.angle.to_degrees()},
            "range": {"bond": ASN_LINK_BOND, "angle": ASN_LINK_ANGLE},
            "psi_deposit": comparison["psi_n_deposit"], "psi": psi,
            "bond_deposit": deposit.map(|d| d.0), "bond": model.0,
            "angle_deposit": deposit.map(|d| d.1), "angle": model.1,
        });
    }
    let residues: Vec<Value> = residue_paths(&fit)
        .into_iter()
        .map(|path| {
            let origin = if !deposit_paths.contains(&path) {
                "added"
            } else if matched.as_ref().is_some_and(|m| !m.contains(&path)) {
                "chosen"
            } else if changed.contains(path.as_str()) {
                "corrected"
            } else {
                "deposited"
            };
            // supported: the support test and the density gate; weak: one of the two (density
            // the map cannot tell from noise at its resolution, or a gain without density of
            // its own); unsupported: neither
            let statistical = assessed.statistical.contains(&path);
            let dense = assessed
                .density
                .get(&path)
                .is_some_and(|f| *f >= DENSITY_GATE);
            let verdict = if supported.contains(&path) {
                "supported"
            } else if statistical || dense {
                "weak"
            } else {
                "unsupported"
            };
            json!({
                "path": path, "residue": tokens.get(&path), "origin": origin, "verdict": verdict,
                "statistical": statistical,
                "density": assessed.density.get(&path),
                "density_deposit": comparison["density_deposit"].get(&path),
                "rmsd": away.per_residue.get(&path),
            })
        })
        .collect();
    let count = |origin: &[&str], verdict: &str| {
        residues
            .iter()
            .filter(|r| {
                origin.contains(&r["origin"].as_str().unwrap_or("")) && r["verdict"] == verdict
            })
            .count()
    };
    let input = fitter.input(None);
    let ensemble_options = EnsembleOptions {
        members,
        seed,
        ..EnsembleOptions::default()
    };
    let mut target_fit: Option<SiteFit> = None;
    let extension = if members > 0 && rescore.is_none() {
        let whole = extend_to.filter(|t| {
            !(contains_tree(t, &sequence).unwrap_or(false)
                && contains_tree(&sequence, t).unwrap_or(false))
        });
        match whole {
            // beyond the model: the whole target fitted from the model, its ensemble beyond the density
            Some(t) => {
                let known = KnownAtoms::of_fit(&fit.problem, &best.x, None);
                let (t_fit, _) = fitter.fit(t, Some(known))?;
                let e = extend_one(&input, &t_fit, &ensemble_options)?;
                target_fit = Some(t_fit);
                Some(e)
            }
            None => Some(extend_one(&input, &fit, &ensemble_options)?),
        }
    } else {
        None
    };
    let model_pdb = glycan_pdb(&[PlacedGlycan {
        problem: &fit.problem,
        site: &fit.site,
        naming: &fit.naming,
        x: &best.x,
    }])?;
    let mut models = format!(
        "REMARK 250 MODEL 1: fit; built: {}\nMODEL        1\n",
        supported.iter().cloned().collect::<Vec<_>>().join(" ")
    );
    models.extend(
        model_pdb
            .lines()
            .filter(|l| l.starts_with("HETATM"))
            .map(|l| format!("{l}\n")),
    );
    models.push_str("ENDMDL\nEND\n");
    let model_text = match rescore {
        Some(r) => r.with_b(&models, &fit.naming),
        None => models,
    };
    // the glycan of this expression system that holds the model, or the system whose glycans do
    let named = holding(suggestions, &sequence);
    let elsewhere = if named.is_some() || !n_glycan {
        None
    } else {
        N_GLYCAN_SUGGESTIONS
            .iter()
            .filter(|(h, _)| !h.is_empty() && *h != host)
            .find_map(|(h, list)| {
                holding(list, &sequence).map(|(n, whole)| (h.to_string(), n, whole))
            })
    };
    let whole_glycan = named
        .as_ref()
        .map(|n| n.1)
        .or(elsewhere.as_ref().map(|e| e.2));
    let typical = named.map(|n| n.0);
    let elsewhere = elsewhere.map(|(h, n, _)| (h, n));
    let glycan = typical.clone().unwrap_or_else(|| "deposited".to_string());
    let weak: Vec<&str> = residues
        .iter()
        .filter(|r| r["verdict"] == "weak")
        .filter_map(|r| r["path"].as_str())
        .collect();
    // the linkage torsions of the final model and of the deposit against GlycoFlow's own
    let torsions = linkage_torsions(
        &fit.problem,
        &KnownAtoms {
            atoms: deposited_atoms.clone(),
            rigid: BTreeSet::new(),
        }
        .on(&fit.problem)
        .x,
        &best.x,
    );
    // the link of a rebuilt side chain in the final model (with `ASN_LINK`)
    if rescore.is_none() && asn["rebuilt"] == true && asn.get("link_refused").is_some() {
        let link = asn_link_geometry(&fit);
        asn["link"] = json!({"bond": link.0, "angle": link.1, "ok": link_ok(link)});
    }
    let mut summary = json!({
        "recipe": recipe_label,
        "anchor": site_residue,
        "link": link,
        "deposit_kept": deposit_kept,
        "pose_kept": pose_kept,
        "fit_preset": preset.name(),
        "deposited": deposited_sequence,
        "deposited_residues": deposit_paths.len(),
        "glycan": glycan, "sequence": sequence,
        "corrections": corrected.changed,
        "relinked": corrected.relinked,
        "asn": asn,
        "deposit_errors": deposit_errors,
        "fit_errors": fit_errors,
        "typical": typical, "elsewhere": elsewhere, "whole_glycan": whole_glycan,
        "added": added,
        "replaced": replaced,
        "residues": residues,
        "deposited_supported": count(&["deposited", "corrected"], "supported"),
        "deposited_weak": count(&["deposited", "corrected"], "weak"),
        "deposited_unsupported": count(&["deposited", "corrected"], "unsupported"),
        "added_supported": count(&["added"], "supported"),
        "comparison": comparison,
        "torsions": torsions,
        "built": supported, "weak": weak,
        "density_fraction": assessed.density,
        "root_gain": assessed.gate.root_gain,
        "clusters": extension.as_ref().and_then(|e| e.ensemble.as_ref()).map(|e| e.clusters.len()),
        "objective": best.terms.total, "loglik": best.terms.loglik,
        "core_rmsd": away.core_rmsd,
        "full_rmsd": away.full_rmsd,
        "resolution": fit.resolution, "sigma": fit.sigma.selected,
        "fits": fits, "fit_seconds": fit_seconds,
    });
    summary["recipe_version"] = json!(RECIPE_VERSION);
    if let Some(chosen) = &sequence_override {
        summary["chosen"] = json!({
            "sequence": chosen, "matched": matched,
            "chosen_supported": count(&["chosen"], "supported"),
            "chosen_weak": count(&["chosen"], "weak"),
            "chosen_unsupported": count(&["chosen"], "unsupported"),
        });
    }
    if let Some(target) = extend_to {
        let model: BTreeSet<String> = residue_paths(&fit);
        let beyond: Vec<String> = sequence_paths(target)?
            .into_keys()
            .filter(|p| !model.contains(p))
            .collect();
        summary["extend_to"] =
            json!({"target": target, "reached": beyond.is_empty(), "beyond": beyond});
    }
    summary["engine"] = json!(env!("CARGO_PKG_VERSION"));
    if !keep_deposit.is_null() {
        summary["keep_deposit"] = keep_deposit;
    }
    // the records of the anchors other than Asn (an N site's line is as it was)
    if !n_linked {
        summary["floor"] = floor_record;
        summary["anomer_test"] = anomer_test;
        if held_polish.is_null() {
            summary["link_polish"] = link_polish;
        } else {
            summary["link_polish_first"] = link_polish;
            summary["link_polish"] = held_polish;
        }
    }
    if link_fix && !asn_link_polish.is_null() {
        summary["link_polish"] = asn_link_polish;
    }
    let extend = match &extension {
        Some(e) => extension_report(e),
        None => json!({
            "built": supported, "weak": weak,
            "density_fraction": assessed.density,
            "root_gain": assessed.gate.root_gain, "density_gate": DENSITY_GATE,
            "ensemble": null,
        }),
    };
    // rescore: the decisions of the first pass around the numbers of the final model
    if let Some(r) = rescore {
        let mut asn = r.first["asn"].clone();
        if let Some(side) = &r.asn {
            let [cg, od1, nd2] = side.map(|(_, x)| x);
            let at = |name: &str| atom_at(structure, &residue, name);
            let chi = match (at("N"), at("CA"), at("CB")) {
                (Some(n), Some(ca), Some(cb)) => Some([
                    dihedral(n, ca, cb, cg).to_degrees(),
                    dihedral(ca, cb, cg, od1).to_degrees(),
                ]),
                _ => None,
            };
            let levels = assessed.levels.as_ref();
            asn["chi"] = json!(chi);
            asn["psi"] = json!(psi);
            asn["loglik"] = json!(best.terms.loglik);
            asn["level"] = json!(levels.and_then(|l| l.fraction(map, &[cg, od1, nd2])));
            asn["shift"] = json!(at("ND2").map(|x| distance(x, nd2)));
            asn["atoms"] = json!({"CG": cg, "OD1": od1, "ND2": nd2});
            asn["rebuilt"] = true.into();
        } else if asn["rebuilt"] == true {
            // the side chain is the deposited one again: as a site whose rebuild was not accepted
            let tried = asn["tried"].as_array().cloned().unwrap_or_default();
            let mut back = json!({"rebuilt": false, "reverted": true, "tried": tried});
            for k in [
                "candidates",
                "chi_deposit",
                "level_deposit_side_chain",
                "loglik_deposit_side_chain",
                "psi_deposit_side_chain",
            ] {
                back[k] = asn[k].clone();
            }
            back["first_pass"] = asn;
            asn = back;
        }
        // how far the final model is from the first pass's, residue by residue
        let p = &fit.problem;
        let mut apart: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
        for (i, e) in r.engine_on(p).iter().enumerate() {
            if let Some(e) = e {
                let sum = apart.entry(p.glycan.res_paths[i].as_str()).or_default();
                sum.0 += distance(*e, best.x[i]).powi(2);
                sum.1 += 1;
            }
        }
        let rms = |(sum, n): (f64, usize)| (sum / n.max(1) as f64).sqrt();
        let all = apart.values().fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let per_residue: BTreeMap<&str, f64> = apart.iter().map(|(k, v)| (*k, rms(*v))).collect();
        let scored = json!({
            "choice": r.sidecar["choice"],
            "engine": {
                "objective": r.first["objective"], "loglik": r.first["loglik"],
                "rmsd": rms(all), "per_residue_rmsd": per_residue,
            },
            "built": assessed.supported(), "statistical": assessed.statistical,
            "asn_moved": r.asn.is_some(),
            "missing_atoms": missing_atoms,
            "deposit_loglik_drift": deposit_drift,
        });
        summary = r.summary(summary, asn, scored, &recipe_label);
    }
    let mut report = json!({
        "name": name, "summary": summary, "stages": stages,
        "fit": site_report(&fit, &input), "extend": extend,
    });
    if let Some(r) = rescore {
        let seconds = t0.elapsed().as_secs_f64();
        let stage = stage_record("final model", &sequence, &fit, &assessed, seconds);
        r.report(&mut report, stage);
    }
    let fitted_pdb = if opts.emit_structure {
        let placed = PlacedGlycan {
            problem: &fit.problem,
            site: &fit.site,
            naming: &fit.naming,
            x: &fit.outcome.basins[fit.outcome.best].x,
        };
        Some(fitted_structure(fitter.protein, &[placed])?.to_pdb_string())
    } else {
        None
    };
    let verdicts = Verdicts::from_summary(&summary);
    let extend_result = target_fit
        .zip(extension)
        .map(|(fit, extension)| ExtendResult { fit, extension });
    Ok(SiteResult {
        summary,
        report,
        model_pdb: model_text,
        fitted_pdb,
        verdicts,
        rescored: rescore.is_some(),
        extend: extend_result,
        fit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_and_methods_parse() {
        let r = parse_site("A:79").unwrap();
        assert_eq!(
            (r.chain.as_str(), r.number, r.insertion_code),
            ("A", 79, None)
        );
        let r = parse_site("B:100A").unwrap();
        assert_eq!(
            (r.chain.as_str(), r.number, r.insertion_code),
            ("B", 100, Some('A'))
        );
        assert!(parse_site("A79").is_err());
        assert_eq!(Method::parse("cryo-EM"), Method::CryoEm);
        assert_eq!(Method::parse("EM"), Method::CryoEm);
        assert_eq!(Method::parse("X-ray"), Method::Xray);
        assert!(version().contains(RECIPE_VERSION));
    }

    #[test]
    fn verdicts_read_a_summary() {
        let summary = json!({
            "recipe": "v2.1", "recipe_version": RECIPE_VERSION, "anchor": "ASN", "glycan": "deposited",
            "sequence": "DGlcpNAcb1-4DGlcpNAcb1-OH", "deposited": "DGlcpNAcb1-4DGlcpNAcb1-OH",
            "link": {"anchor": "ASN", "psi": 12.0, "psi_deposit": 13.0, "bond": 1.45, "angle": 123.0},
            "asn": {"rebuilt": false, "tried": [], "worse_refused": 3, "link_refused": 0},
            "residues": [
                {"path": "r", "residue": "DGlcpNAcb", "origin": "deposited", "verdict": "supported", "statistical": true, "density": 0.8, "density_deposit": 0.7, "rmsd": 0.2},
                {"path": "r/4", "residue": "DGlcpNAcb", "origin": "deposited", "verdict": "weak", "statistical": false, "density": 0.5}
            ],
            "deposited_supported": 1, "deposited_weak": 1, "deposited_unsupported": 0, "added_supported": 0,
            "added": [], "replaced": [], "comparison": {"from_deposit": true, "deposit": {"loglik": 4.0, "objective": 9.0}},
            "fit_errors": [{"path": "r", "kind": "link", "fit": 12.0}], "deposit_errors": [],
            "loglik": 5.0, "objective": 8.0, "deposit_kept": null, "pose_kept": null, "fits": 1
        });
        let v = Verdicts::from_summary(&summary);
        assert_eq!(v.recipe_version, RECIPE_VERSION);
        assert_eq!(v.residues.len(), 2);
        assert_eq!(v.residues[1].verdict, "weak");
        assert_eq!((v.deposited_supported, v.deposited_weak), (1, 1));
        assert!(v.from_deposit && v.deposit_kept.is_none());
        let asn = v.asn.unwrap();
        // psi 12 deg: the amide is cis in the model, kept and flagged
        assert!(asn.cis_amide && !asn.rebuilt);
        assert_eq!(asn.worse_refused, Some(3));
        assert_eq!(v.fit_errors[0].kind, "link");
        assert_eq!(v.deposit_loglik, Some(4.0));
    }
}
