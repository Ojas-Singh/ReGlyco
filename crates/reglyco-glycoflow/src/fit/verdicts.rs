//! The decisions and verdicts of a fit, typed: what the database publishes about a site, read from
//! the site's summary (`SiteResult::summary`), which stays the full record.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// What the map says about one residue of the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidueVerdict {
    /// the residue's path in the glycan tree (`r` is the root; `r/1` a residue linked to it)
    pub path: String,
    /// the residue's GLYCAM token with its anomer (`DGlcpNAcb`)
    pub residue: Option<String>,
    /// `deposited`, `corrected` (anomer or linkage changed by the correction), `added`, or `chosen`
    /// (in the glycan the caller chose, not the deposit's)
    pub origin: String,
    /// `supported` (the support test and the density gate), `weak` (one of the two) or `unsupported`
    pub verdict: String,
    /// passes the statistical support test
    pub statistical: bool,
    /// density of the residue in the model, as the fraction of the way from solvent to protein level
    pub density: Option<f64>,
    /// the same for the deposited coordinates
    pub density_deposit: Option<f64>,
    /// distance of the residue from the deposit (A)
    pub rmsd: Option<f64>,
}

/// One chemistry flag of the deposit or of the model: `kind` is `acetyl`, `ring`, `linkage`,
/// `residue`, `link` (a cis amide, or a bond or angle at the link atom outside its range) or
/// `anomer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorFlag {
    pub path: String,
    pub kind: String,
    /// for `link`: `bond`, `angle`, `plane` or `link`
    pub measure: Option<String>,
    /// the value in the deposit (where the flag is the deposit's)
    pub deposit: Option<Value>,
    /// the value in the model
    pub fit: Option<Value>,
}

/// The link between the anchor and the root of the glycan, in the model and in the deposit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkVerdict {
    pub anchor: String,
    /// psi_N (degrees; Asn: the amide CB-CG-ND2-C1, about 180 when trans) of the model and the deposit
    pub psi: Option<f64>,
    pub psi_deposit: Option<f64>,
    pub bond: Option<f64>,
    pub bond_deposit: Option<f64>,
    pub angle: Option<f64>,
    pub angle_deposit: Option<f64>,
}

/// The asparagine side chain of an N-linked site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsnVerdict {
    /// the side chain was rebuilt (CG, OD1, ND2 in `atoms` are not the deposited ones)
    pub rebuilt: bool,
    /// the rebuild was taken on the chemistry's account (the map was silent)
    pub chemistry: bool,
    /// the amide is cis in the model (kept and flagged: the deposited side chain stays)
    pub cis_amide: bool,
    /// trials refused for the link alone, the ring, the root's face, and for costing density
    pub link_refused: Option<u64>,
    pub ring_refused: Option<u64>,
    pub face_refused: Option<u64>,
    pub worse_refused: Option<u64>,
    /// chi1 and chi2 of the rebuilt side chain (degrees)
    pub chi: Option<[f64; 2]>,
    /// CG, OD1 and ND2 of the rebuilt side chain
    pub atoms: Option<[[f64; 3]; 3]>,
}

/// The decisions and verdicts of one site, read from its summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Verdicts {
    /// the label of the records' `recipe` field, and the version of the recipe
    pub recipe: String,
    pub recipe_version: String,
    pub anchor: String,
    /// the glycan of the expression system the model is (`typical`), or `deposited`
    pub glycan: String,
    /// the GLYCAM sequence of the model and of the deposit (before the correction)
    pub sequence: String,
    pub deposited_sequence: String,
    pub residues: Vec<ResidueVerdict>,
    pub deposited_supported: u64,
    pub deposited_weak: u64,
    pub deposited_unsupported: u64,
    pub added_supported: u64,
    /// residues added by growth, and residues without density re-placed by GlycoFlow
    pub added: Vec<String>,
    pub replaced: Vec<String>,
    /// the model is the deposited pose refined (it did not leave the deposit's basin)
    pub from_deposit: bool,
    /// log-likelihood and objective of the model and of the deposit with ideal geometry, on the same map
    pub loglik: Option<f64>,
    pub objective: Option<f64>,
    pub deposit_loglik: Option<f64>,
    pub deposit_objective: Option<f64>,
    /// rmsd of the model from the deposit over the whole glycan and over the core (A)
    pub full_rmsd: Option<f64>,
    pub core_rmsd: Option<f64>,
    /// the deposit is the model because the fit scored below it (the deposit floor): why
    pub deposit_kept: Option<Value>,
    /// the pose guard gave the site back to the deposit's basin: the pose it rejected
    pub pose_kept: Option<Value>,
    pub asn: Option<AsnVerdict>,
    pub link: Option<LinkVerdict>,
    /// the link was refined with the link held (`link_polish`): the record
    pub link_polish: Option<Value>,
    /// flags of the deposit and of the model
    pub deposit_errors: Vec<ErrorFlag>,
    pub fit_errors: Vec<ErrorFlag>,
    /// the data weight of the final refinement the model took (1: none)
    pub data_weight: Option<f64>,
    pub resolution: Option<f64>,
    pub fits: Option<u64>,
    pub fit_seconds: Option<f64>,
    /// a chosen glycan (`FitInput::sequence`): its sequence and the deposited paths that are its start
    pub chosen: Option<Value>,
    /// an extension (`FitInput::extend_to`): `{target, reached, beyond[]}`, `beyond` the target's
    /// residue paths that the model does not hold
    pub extend_to: Option<Value>,
}

fn flags(v: &Value) -> Vec<ErrorFlag> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|e| ErrorFlag {
            path: e["path"].as_str().unwrap_or("").to_string(),
            kind: e["kind"].as_str().unwrap_or("").to_string(),
            measure: e["measure"].as_str().map(str::to_string),
            deposit: Some(e["deposit"].clone()).filter(|v| !v.is_null()),
            fit: Some(e["fit"].clone()).filter(|v| !v.is_null()),
        })
        .collect()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.as_str().map(str::to_string))
        .collect()
}

impl Verdicts {
    /// Read the verdicts from a site's summary.
    pub fn from_summary(s: &Value) -> Self {
        let text = |k: &str| s[k].as_str().unwrap_or("").to_string();
        let count = |k: &str| s[k].as_u64().unwrap_or(0);
        let comparison = &s["comparison"];
        let residues = s["residues"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|r| ResidueVerdict {
                path: r["path"].as_str().unwrap_or("").to_string(),
                residue: r["residue"].as_str().map(str::to_string),
                origin: r["origin"].as_str().unwrap_or("").to_string(),
                verdict: r["verdict"].as_str().unwrap_or("").to_string(),
                statistical: r["statistical"].as_bool().unwrap_or(false),
                density: r["density"].as_f64(),
                density_deposit: r["density_deposit"].as_f64(),
                rmsd: r["rmsd"].as_f64(),
            })
            .collect();
        let link = &s["link"];
        let psi = link["psi"].as_f64();
        let asn = (s["anchor"] == "ASN").then(|| {
            let a = &s["asn"];
            let atoms = a["atoms"].as_object().and_then(|o| {
                let p = |k: &str| {
                    let v = o.get(k)?;
                    Some([v[0].as_f64()?, v[1].as_f64()?, v[2].as_f64()?])
                };
                Some([p("CG")?, p("OD1")?, p("ND2")?])
            });
            let chi = a["chi"]
                .as_array()
                .and_then(|c| Some([c.first()?.as_f64()?, c.get(1)?.as_f64()?]));
            AsnVerdict {
                rebuilt: a["rebuilt"] == true,
                chemistry: a["chemistry"] == true,
                cis_amide: psi.is_some_and(|p| p.abs() < 90.0),
                link_refused: a["link_refused"].as_u64(),
                ring_refused: a["ring_refused"].as_u64(),
                face_refused: a["face_refused"].as_u64(),
                worse_refused: a["worse_refused"].as_u64(),
                chi,
                atoms,
            }
        });
        Self {
            recipe: text("recipe"),
            recipe_version: text("recipe_version"),
            anchor: text("anchor"),
            glycan: text("glycan"),
            sequence: text("sequence"),
            deposited_sequence: text("deposited"),
            residues,
            deposited_supported: count("deposited_supported"),
            deposited_weak: count("deposited_weak"),
            deposited_unsupported: count("deposited_unsupported"),
            added_supported: count("added_supported"),
            added: strings(&s["added"]),
            replaced: strings(&s["replaced"]),
            from_deposit: comparison["from_deposit"] == true,
            loglik: s["loglik"].as_f64(),
            objective: s["objective"].as_f64(),
            deposit_loglik: comparison["deposit"]["loglik"].as_f64(),
            deposit_objective: comparison["deposit"]["objective"].as_f64(),
            full_rmsd: s["full_rmsd"].as_f64(),
            core_rmsd: s["core_rmsd"].as_f64(),
            deposit_kept: Some(s["deposit_kept"].clone()).filter(|v| !v.is_null()),
            pose_kept: Some(s["pose_kept"].clone()).filter(|v| !v.is_null()),
            asn,
            link: (!link.is_null()).then(|| LinkVerdict {
                anchor: link["anchor"].as_str().unwrap_or("").to_string(),
                psi,
                psi_deposit: link["psi_deposit"].as_f64(),
                bond: link["bond"].as_f64(),
                bond_deposit: link["bond_deposit"].as_f64(),
                angle: link["angle"].as_f64(),
                angle_deposit: link["angle_deposit"].as_f64(),
            }),
            link_polish: Some(s["link_polish"].clone()).filter(|v| !v.is_null()),
            deposit_errors: flags(&s["deposit_errors"]),
            fit_errors: flags(&s["fit_errors"]),
            data_weight: comparison["data_weight"].as_f64(),
            resolution: s["resolution"].as_f64(),
            fits: s["fits"].as_u64(),
            fit_seconds: s["fit_seconds"].as_f64(),
            chosen: Some(s["chosen"].clone()).filter(|v| !v.is_null()),
            extend_to: Some(s["extend_to"].clone()).filter(|v| !v.is_null()),
        }
    }
}
