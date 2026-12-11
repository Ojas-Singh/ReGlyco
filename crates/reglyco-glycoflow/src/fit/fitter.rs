//! One fit of the site: a glycan sequence, started also at the `known` atoms.

use std::collections::{BTreeMap, BTreeSet};

use glysys::{ResidueId, Structure};
use reglyco_density::DensityMap;

use crate::GlycoflowModel;
use crate::known::KnownAtoms;
use crate::problem::V3;
use crate::workflow::{SiteFit, SiteRequest, WorkflowInput, WorkflowOptions, fit_one, place_one};

use super::Error;
use super::assess::{Assessed, assess};
use super::final_model::FinalModel;

pub(super) struct Fitter<'a> {
    pub(super) structure: &'a Structure,
    pub(super) text: Option<&'a str>,
    pub(super) map: &'a DensityMap,
    pub(super) model: &'a GlycoflowModel,
    pub(super) protein: &'a Structure,
    pub(super) residue: ResidueId,
    pub(super) options: WorkflowOptions,
}

impl<'a> Fitter<'a> {
    /// The same fits with atoms of the site residue moved: `protein` has them there.
    pub(super) fn moved<'b>(&self, protein: &'b Structure, atoms: &[(&str, V3)]) -> Fitter<'b>
    where
        'a: 'b,
    {
        let mut options = self.options.clone();
        options.site.moved = atoms.iter().map(|(n, x)| (n.to_string(), *x)).collect();
        Fitter {
            structure: self.structure,
            text: self.text,
            map: self.map,
            model: self.model,
            protein,
            residue: self.residue.clone(),
            options,
        }
    }

    pub(super) fn input(&self, known: Option<KnownAtoms>) -> WorkflowInput<'_> {
        let mut options = self.options.clone();
        options.known = known;
        WorkflowInput {
            structure: self.structure,
            structure_text: self.text,
            map: self.map,
            sites: Vec::new(),
            model: self.model,
            options,
        }
    }

    pub(super) fn fit(
        &self,
        sequence: &str,
        known: Option<KnownAtoms>,
    ) -> Result<(SiteFit, Assessed), Error> {
        let input = self.input(known);
        let request = SiteRequest {
            residue: self.residue.clone(),
            sequence: Some(sequence.to_string()),
        };
        let fit = fit_one(&input, &request, self.protein)?;
        let assessed = assess(&fit, self.map, &self.options);
        Ok((fit, assessed))
    }

    /// The glycan `sequence` at the atoms of a final model: no search and no refinement.
    pub(super) fn place(
        &self,
        sequence: &str,
        model: &FinalModel,
    ) -> Result<(SiteFit, Assessed), Error> {
        self.place_atoms(sequence, &model.atoms, model.torsions.as_deref())
    }

    /// The glycan `sequence` at these atoms (by tree path and GLYCAM name), as [`Self::place`].
    pub(super) fn place_atoms(
        &self,
        sequence: &str,
        atoms: &BTreeMap<(String, String), V3>,
        torsions: Option<&[f64]>,
    ) -> Result<(SiteFit, Assessed), Error> {
        let input = self.input(None);
        let request = SiteRequest {
            residue: self.residue.clone(),
            sequence: Some(sequence.to_string()),
        };
        let atoms = KnownAtoms {
            atoms: atoms.clone(),
            rigid: BTreeSet::new(),
        };
        let fit = place_one(&input, &request, self.protein, &atoms, torsions)?;
        let assessed = assess(&fit, self.map, &self.options);
        Ok((fit, assessed))
    }
}
