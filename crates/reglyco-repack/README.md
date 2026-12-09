# reglyco-repack

Where the first sugar of an N-glycan goes on a protein: candidate poses of the
glycosylated asparagine, their scoring and the choice among them. This is the
deterministic part of GlycoRepack's "Mode A", ported to Rust for ReGlyco.

```rust
use reglyco_repack::{packer::PackerAnchor, pocket::Pocket, stage1};

// `pocket`: the anchor and the residues around it, side chains packed, no sugar.
// `packer`: where the side-chain packer would put the anchor's own side chain.
let shortlist = stage1(&pocket, &packer).expect("an anchor with N, CA and CB");
for candidate in &shortlist {
    // candidate.pose.side: CG, ND2, OD1; candidate.pose.root: the GlcNAc's 14 heavy atoms.
}
```

1. `grid`: 720 poses (χ1 × χ2 × glycosidic φ), built by `glyco` from the
   anchor's N, CA and CB with the refit's bond lengths, angles and chair.
2. `features`: sixteen terms per pose against the pocket (the packer's density
   of χ1 and χ2, the refit's priors, clashes, hydrogen bonds, CH–π stacking,
   contacts).
3. `score::Scorer`: a fixed weighted sum, and a diverse short list of twelve.
4. `score::Rerank`: after the first five are relaxed with the protein around
   them, the final choice from their energies and three of the terms.

Running the packer and the relaxation is the caller's part; `packer` defines
what the packer must supply.

`tables/` holds the pipeline's exported constants (`tables/PROVENANCE.md`).
`tests/parity.rs` compares the crate with the pipeline's own numbers. Over the
whole of its two open benchmark sets (157 deposited backbones, 126 AlphaFold 3
backbones) every term agrees to the fixtures' rounding and the short list of
twelve is the same at all 283 sites
(`cargo run --release -p reglyco-repack --example stage1_parity`).

Scope: asparagine with GlcNAc. The pipeline's other anchors and sugars are not
ported.
