//! The final model of a site: the glycan as a later stage left it (the refinement against the
//! diffraction data), scored by the same records as a fit, without a search.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::known::KnownAtoms;
use crate::output::ResidueNaming;
use crate::problem::{SiteProblem, V3};
use crate::site::atom_rename;

use super::Error;

/// Chain, number and insertion code of the residue of a HETATM record, and its atom name.
fn record_atom(line: &str) -> Option<((String, i32, Option<char>), &str)> {
    let insertion = line.get(26..27)?.chars().next().filter(|c| *c != ' ');
    let residue = (
        line.get(21..22)?.to_string(),
        line.get(22..26)?.trim().parse().ok()?,
        insertion,
    );
    Some((residue, line.get(12..16)?.trim()))
}

/// The final model of a site, made of its fit by a later stage (the refinement against the
/// diffraction data, which also chooses between the fit and the deposit): `<name>.final.json`
/// beside the files of the first pass,
/// `{"choice", "residues": [{"path", "ccd", "atoms": [[name, x, y, z, B], ...]}], "asn", "xray"}`,
/// with the heavy atoms of every residue of the fitted model under their PDB names and, in `asn`,
/// CG, OD1 and ND2 of the asparagine where they are not the deposited ones. With `PDBWIDE_FINAL`
/// the runner scores this model in place of fitting one.
pub struct FinalModel {
    /// the stage's own record
    pub(super) sidecar: Value,
    /// the result of the first pass, and its report
    pub(super) first: Value,
    pub(super) report: Value,
    /// the atoms by tree path and GLYCAM name, and the model of the first pass likewise
    pub(super) atoms: BTreeMap<(String, String), V3>,
    pub(super) engine: BTreeMap<(String, String), V3>,
    /// B-factors by tree path and PDB atom name
    pub(super) b: BTreeMap<(String, String), f64>,
    /// residue names by tree path
    pub(super) ccd: BTreeMap<String, String>,
    /// the side chain of the asparagine, when it is not the deposited one
    pub(super) asn: Option<[(&'static str, V3); 3]>,
    /// the torsions no heavy atom determines, as the first pass had them
    pub(super) torsions: Option<Vec<f64>>,
}

impl FinalModel {
    /// The final model of a site from what its stages wrote: `sidecar` is `<name>.final.json`,
    /// `report` the first pass's `<name>.json`, `first` its result (the `result` of its row of
    /// `results.jsonl`), and `first_pdb` its model `<name>.pdb`.
    pub fn new(
        sidecar: Value,
        report: Value,
        first: Value,
        first_pdb: &str,
    ) -> Result<Self, Error> {
        let glycam = |ccd: &str, pdb: &str| {
            let renamed = atom_rename(ccd).iter().find(|(p, _)| *p == pdb);
            renamed.map_or(pdb, |(_, g)| *g).to_string()
        };
        let point = |v: &Value| -> Option<V3> {
            Some([
                v.get(0)?.as_f64()?,
                v.get(1)?.as_f64()?,
                v.get(2)?.as_f64()?,
            ])
        };
        let (mut atoms, mut b, mut ccd) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let residues = sidecar["residues"].as_array();
        for r in residues.ok_or("final model without residues")? {
            let (Some(path), Some(name)) = (r["path"].as_str(), r["ccd"].as_str()) else {
                return Err("final model: residue without path or ccd".into());
            };
            ccd.insert(path.to_string(), name.to_string());
            for a in r["atoms"].as_array().into_iter().flatten() {
                let (Some(atom), Some(x), Some(y), Some(z)) =
                    (a[0].as_str(), a[1].as_f64(), a[2].as_f64(), a[3].as_f64())
                else {
                    return Err(format!("final model: atom of {path} unreadable").into());
                };
                atoms.insert((path.to_string(), glycam(name, atom)), [x, y, z]);
                if let Some(v) = a[4].as_f64() {
                    b.insert((path.to_string(), atom.to_string()), v);
                }
            }
        }
        // the model of the first pass, from its file and the residue names of its report
        let mut naming = BTreeMap::new();
        for n in report["fit"]["naming"].as_array().into_iter().flatten() {
            let insertion = n["insertion_code"].as_str().and_then(|s| s.chars().next());
            let (Some(chain), Some(number), Some(path), Some(name)) = (
                n["chain"].as_str(),
                n["number"].as_i64(),
                n["path"].as_str(),
                n["ccd"].as_str(),
            ) else {
                return Err("report of the first pass: residue names unreadable".into());
            };
            naming.insert((chain.to_string(), number as i32, insertion), (path, name));
        }
        let mut engine = BTreeMap::new();
        for line in first_pdb.lines() {
            if line.starts_with("ENDMDL") {
                break;
            }
            if !line.starts_with("HETATM") {
                continue;
            }
            let coordinate = |k: usize| line.get(k..k + 8)?.trim().parse::<f64>().ok();
            let (Some((residue, atom)), Some(x), Some(y), Some(z)) = (
                record_atom(line),
                coordinate(30),
                coordinate(38),
                coordinate(46),
            ) else {
                return Err("model of the first pass: record unreadable".into());
            };
            let (path, name) = naming
                .get(&residue)
                .ok_or("model of the first pass: residue not in its report")?;
            engine.insert((path.to_string(), glycam(name, atom)), [x, y, z]);
        }
        // the side chain of the asparagine: the final model's; without one, the one its glycan
        // was fitted on (the rebuilt one under the fit, the deposited one under the deposit)
        let rebuilt = &first["asn"]["atoms"];
        let side = match (&sidecar["asn"], sidecar["choice"].as_str()) {
            (Value::Null, Some("deposit")) => &Value::Null,
            (Value::Null, _) => rebuilt,
            (given, _) => given,
        };
        let asn = match side {
            Value::Null => None,
            s => Some(["CG", "OD1", "ND2"].map(|k| (k, point(&s[k])))),
        };
        let asn = match asn {
            Some(a) if a.iter().any(|(_, x)| x.is_none()) => {
                return Err("final model: asparagine without CG, OD1 and ND2".into());
            }
            Some(a) => Some(a.map(|(k, x)| (k, x.unwrap_or_default()))),
            None => None,
        };
        let torsions = report["fit"]["best"]["torsions_rad"]
            .as_array()
            .map(|t| t.iter().filter_map(Value::as_f64).collect());
        Ok(Self {
            sidecar,
            first,
            report,
            atoms,
            engine,
            b,
            ccd,
            asn,
            torsions,
        })
    }

    /// The strings of a list of the first pass's result.
    pub(super) fn list(&self, key: &str) -> Vec<String> {
        let items = self.first[key].as_array().into_iter().flatten();
        items
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()
    }

    /// The model of the first pass on the atoms of `p`.
    pub(super) fn engine_on(&self, p: &SiteProblem) -> Vec<Option<V3>> {
        KnownAtoms {
            atoms: self.engine.clone(),
            rigid: BTreeSet::new(),
        }
        .on(p)
        .x
    }

    /// The result of a rescored site from that of the final model (`summary`, made as a fit's):
    /// the decisions of the first pass, the numbers of the final coordinates. `asn` is the first
    /// pass's record with the final side chain, `scored` what only this pass knows.
    pub(super) fn summary(
        &self,
        mut summary: Value,
        asn: Value,
        scored: Value,
        recipe: &str,
    ) -> Value {
        let first = &self.first;
        summary["recipe"] = json!(recipe);
        // the first pass kept the deposit: that stays on record beside what this pass decided
        if !first["deposit_kept"].is_null() {
            summary["deposit_kept_first_pass"] = first["deposit_kept"].clone();
        }
        for k in [
            "added",
            "replaced",
            "built",
            "weak",
            "deposited_supported",
            "deposited_weak",
            "deposited_unsupported",
            "added_supported",
            "clusters",
            "fits",
            "fit_seconds",
        ] {
            summary[k] = first[k].clone();
        }
        summary["asn"] = asn;
        let same = |a: &Value, b: &Value, keys: &[&str]| keys.iter().all(|k| a[*k] == b[*k]);
        let of_first = |list: &str, item: &Value, keys: &[&str]| {
            let items = first[list].as_array().into_iter().flatten();
            items.into_iter().find(|f| same(f, item, keys)).cloned()
        };
        for r in summary["residues"].as_array_mut().into_iter().flatten() {
            if let Some(f) = of_first("residues", r, &["path"]) {
                for k in ["origin", "verdict", "statistical", "density_deposit"] {
                    r[k] = f[k].clone();
                }
            }
        }
        for t in summary["torsions"].as_array_mut().into_iter().flatten() {
            if let Some(f) = of_first("torsions", t, &["kind", "path", "atoms"]) {
                for k in ["deposit", "deposit_percentile", "samples"] {
                    t[k] = f[k].clone();
                }
            }
        }
        // the errors of the deposit are the first pass's, with the measure on the final model
        let mut errors = first["deposit_errors"].clone();
        for e in errors.as_array_mut().into_iter().flatten() {
            if matches!(e["kind"].as_str(), Some("acetyl" | "ring" | "link")) {
                let now = summary["deposit_errors"].as_array().into_iter().flatten();
                e["fit"] = now
                    .into_iter()
                    .find(|n| same(n, e, &["path", "kind"]))
                    .map_or(Value::Null, |n| n["fit"].clone());
            }
        }
        summary["deposit_errors"] = errors;
        summary["xray"] = self.sidecar["xray"].clone();
        summary["final"] = scored;
        summary
    }

    /// The records of the model with the B-factors of the final model (an atom without one: the
    /// mean of its residue).
    pub(super) fn with_b(&self, records: &str, naming: &[ResidueNaming]) -> String {
        let path_of: BTreeMap<(String, i32, Option<char>), &str> = naming
            .iter()
            .map(|n| {
                (
                    (n.chain.clone(), n.number, n.insertion_code),
                    n.path.as_str(),
                )
            })
            .collect();
        let mean = |path: &str| {
            let b: Vec<f64> = self
                .b
                .iter()
                .filter(|(k, _)| k.0 == path)
                .map(|(_, b)| *b)
                .collect();
            (!b.is_empty()).then(|| b.iter().sum::<f64>() / b.len() as f64)
        };
        let mut out = String::new();
        for line in records.lines() {
            let b = record_atom(line)
                .filter(|_| line.starts_with("HETATM") && line.len() >= 66)
                .and_then(|(residue, atom)| {
                    let path = *path_of.get(&residue)?;
                    let own = self.b.get(&(path.to_string(), atom.to_string())).copied();
                    own.or_else(|| mean(path))
                });
            match b {
                Some(b) => out.push_str(&format!("{}{b:>6.2}{}\n", &line[..60], &line[66..])),
                None => out.push_str(&format!("{line}\n")),
            }
        }
        out
    }

    /// The report of a rescored site from that of the final model: the stages and the search of
    /// the first pass around it.
    pub(super) fn report(&self, report: &mut Value, stage: Value) {
        let first = &self.report;
        let mut stages = first["stages"].clone();
        if let Some(s) = stages.as_array_mut() {
            s.push(stage);
        }
        report["stages"] = stages;
        if first["extend"]["ensemble"].is_null() {
            report["extend"]["weak"] = first["extend"]["weak"].clone();
        } else {
            report["extend"] = first["extend"].clone();
        }
        for k in [
            "basins",
            "support",
            "supported_residues",
            "unsupported_residues",
            "free_torsions",
            "alternatives",
            "completions",
            "maxent",
        ] {
            report["fit"][k] = first["fit"][k].clone();
        }
        let deviation = report["fit"]["costs"]["prior_deviation"].take();
        report["fit"]["costs"] = first["fit"]["costs"].clone();
        report["fit"]["costs"]["prior_deviation"] = deviation;
        report["fit"]["best"]["basin"] = Value::Null;
    }
}
