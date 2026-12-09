//! GlycoRepack for ReGlyco: where the first sugar of an N-glycan goes.
//!
//! Given the protein with its side chains packed and no sugar, Stage 1 builds
//! 720 candidate poses of the glycosylated asparagine (χ1, χ2 and the
//! glycosidic φ on a grid, [`grid`]), gives each sixteen terms against its
//! pocket ([`features`]), scores them with a fixed linear scorer and keeps a
//! diverse short list ([`score::Scorer`]). The candidates of the short list
//! are then relaxed with the protein around them and one is chosen
//! ([`score::Rerank`]).
//!
//! The constants, the scorer, the prior and the rerank weights are those of
//! the GlycoRepack pipeline ("Mode A"), exported from it into `tables/`
//! (`tables/PROVENANCE.md`). This crate is the port of its deterministic part;
//! the tests compare it with the pipeline's own numbers.

pub mod features;
pub mod geometry;
pub mod glyco;
pub mod grid;
pub mod packer;
pub mod pocket;
pub mod prior;
pub mod score;

use features::Terms;
use grid::Pose;
use packer::PackerAnchor;
use pocket::Pocket;

/// One candidate of the short list.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Index in the 720-pose grid.
    pub index: usize,
    pub pose: Pose,
    pub terms: Terms,
    pub score: f64,
    /// Deepest van der Waals overlap with the pocket (Å).
    pub overlap: f64,
}

/// Stage 1 for one site: the diverse short list, best first by the
/// pipeline's selection order. `None` when the anchor lacks N, CA or CB.
pub fn stage1(pocket: &Pocket, packer: &PackerAnchor) -> Option<Vec<Candidate>> {
    let anchor = pocket.anchor()?;
    let candidates = grid::candidates(packer.input_chi[0]);
    let poses = grid::poses(anchor, &candidates);
    let terms = features::site_terms(pocket, &poses, packer, prior::Prior::frozen());
    let scorer = score::Scorer::frozen();
    let scores = terms
        .iter()
        .map(|(terms, _)| scorer.score(terms))
        .collect::<Vec<_>>();
    Some(
        scorer
            .diverse(&scores, &candidates, scorer.shortlist())
            .into_iter()
            .map(|index| Candidate {
                index,
                pose: poses[index],
                terms: terms[index].0,
                score: scores[index],
                overlap: terms[index].1,
            })
            .collect(),
    )
}
