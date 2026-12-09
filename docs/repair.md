# Repair

`reglyco repair` and the browser's Repack put right the chemistry of N-glycans
a model already has, without moving them: atoms of the first sugar inside the
protein, a twisted Asn–GlcNAc amide, a short N–C1 bond. It is for co-folded
predictions (AlphaFold 3 and the like) and for glycans ReGlyco has just built.

```
reglyco repair --input model.pdb --output repaired
```

writes `repaired/structure.pdb` and `repaired/repair.json`. In a workflow
request it is `options.repack`: a Build repairs the N-glycans it built, and
`relax` repairs the ones its input has (`analysis.repack`, artifact
`pre-repack.pdb`).

## What it does

For every asparagine whose ND2 is bonded to the C1 of a sugar:

1. Take the protein residues with an atom within 16 Å of the anchor's CB, in
   runs of at least three along the chain, with the whole glycan. If GlySys
   cannot parameterize the glycan, drop residues from the outside in, down to
   the first sugar.
2. Parameterize with ff14SB + GLYCAM06j.
3. Free the glycan, the anchor's side chain (CB, CG, OD1, ND2) and the side
   chains with a heavy atom within 5 Å of the glycan or of the anchor's amide;
   hydrogens follow their heavy atom. The backbone and everything else stay.
4. Minimize the OBC2 energy with L-BFGS (150 iterations), with every free
   heavy atom tethered to its start (`E = 8 d²` kcal/mol, d in Å) and the
   CB–CG–ND2–C1 dihedral restrained to trans (`E = 25 (|φ| − π)²`, φ in rad).
5. Write the new positions of the free atoms back into the model.

Sites are done in turn. A site that cannot be repaired keeps its coordinates
and says why in the report; the run goes on.

Each site reports, before and after: the largest van der Waals overlap of the
first sugar and of the whole glycan with the rest of the protein (above 0.6 Å
is a severe clash), the amide's deviation from planar (above 15° is twisted),
the N–C1 bond, the CG–ND2–C1 angle and how far the worst ring is from a chair;
and how far the first sugar and the glycan moved.

## Where the numbers come from

The protocol and its constants are "Mode B" of GlycoRepack, fixed there on
development data before it was run once on a locked set of structures
released after 2024. This crate is a port of that pipeline (Python around
GlySys, SciPy's L-BFGS-B) to Rust (`glysys-opt`'s L-BFGS). The two were
compared on the 126 open sites the pipeline was benchmarked on: AlphaFold 3
co-folds of glycoproteins released after its training cut-off, scored against
the PDB-wide refit of the deposited glycan. Percentages are weighted by
sequence cluster, as in the pipeline's own table.

| | AlphaFold 3 model | Python pipeline | this crate |
|---|---|---|---|
| sites repaired | | 126 / 126 | 126 / 126 |
| first-sugar RMSD to the refit, mean (Å) | 1.803 | 1.818 | 1.818 |
| severe clash, first sugar + Asn (%) | 14.9 | 0.0 | 0.0 |
| severe clash, whole glycan (%) | 18.4 | 2.1 | 3.2 |
| amide more than 15° from planar (%) | 36.3 | 0.4 | 1.2 |
| N–C1 bond, mean (Å) | 1.353 | 1.433 | 1.433 |
| shift of the first sugar, median / 95th percentile (Å) | | 0.118 / 0.212 | 0.119 / 0.212 |
| seconds per site, median, one core | | 79 | 8 |

Site by site the two repaired first sugars lie a median 0.010 Å apart (95th
percentile 0.043, largest 0.060), and their RMSD to the refit differs by at
most 0.021 Å.

The two rows that differ:

- **Whole-glycan clash.** At one site (9EJW B:66) neither implementation can
  parameterize the full seven-residue glycan and both repair the first sugar
  alone. The pipeline then measures the clash of the atoms it minimized; this
  crate measures the whole glycan, whose untouched outer residues still clash.
- **Twisted amide.** Three sites of one entry (7ZE9) end at 16.0–16.7° here
  and at 14.8–15.4° in the pipeline, either side of the 15° line. The sugar is
  wedged there, and neither minimizer has converged after 150 iterations.

On the locked set the pipeline itself gave: first-sugar RMSD 2.264 → 2.286 Å,
severe clash 9.6% → 1.1%, twisted amides 35.5% → 1.1%, N–C1 1.332 → 1.432 Å
(175 sites). This crate has not been run on that set and will not be: the set
was for one use.

## Limits

- N-linked glycans only. O-, C- and S-linked glycans are left as they are.
- Each site is minimized with its own glycan only. Another glycan within the
  16 Å is not part of the system, so two glycans that clash with each other
  are not separated.
- The pose is kept. A first sugar in the wrong place stays in the wrong
  place, with good chemistry.
- Measured on AlphaFold 3 models. Other co-folding methods have not been
  tried.
