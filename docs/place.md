# Place

`reglyco place` and a Build with Repack decide where the first sugar of an
N-glycan goes from the protein around the asparagine, instead of from the
attachment angles alone.

```
reglyco place --input protein.pdb --site A:123 --packer packer.safetensors --output placed
```

writes `placed/placement.json`. In a workflow request it is `options.repack`
on a Build (`uniprot`, `site_build`) together with the asset
`packer.safetensors`: every asparagine that is about to get a glycan is placed
first, the placed side chains are written into the protein, the search is held
to the placed attachment angles at those sites (it still chooses the conformer
of the rest of the glycan), and Repair follows as usual. `analysis.place`
lists the sites. Without the asset nothing is placed and the Build runs as
before.

A placement is of the first sugar alone. Where the search finds no conformer
of the rest of the glycan that fits on it without a clash, the site is
released: it gets its own attachment distribution back, the search runs once
more, and the site says `released` in `analysis.place`.

## What it does

For one asparagine:

1. **Pack.** LigandMPNN's side-chain packer (`reglyco-packer`) rebuilds every
   side chain within 25 Å of the site without any sugar, three passes, taking
   the likeliest rotamer each time. It is then asked where it would put the
   asparagine's own χ1, and its χ2 in each χ1 well, with the side chain hidden.
2. **Score.** 720 poses of the glycosylated asparagine (χ1, χ2, the glycosidic
   φ) are scored against the packed pocket by sixteen terms and a fixed convex
   scorer; a diverse short list of twelve is kept (`reglyco-repack`).
3. **Relax.** For each of the first five, the packer repacks the pocket with
   the sugar present as ligand context, and the side chains within 5.5 Å of
   any of the twelve poses take their new rotamers. The candidate is pushed
   out of any atom it sits inside, parameterized with its surroundings (16 Å,
   ff14SB + GLYCAM06j) and minimized in OBC2 for 150 L-BFGS iterations: the
   asparagine's side chain, the sugar and those neighbours move, the backbone
   does not, and the CB–CG–ND2–C1 dihedral is restrained to trans
   (`E = 25 (|φ| − π)²`, φ in rad).
4. **Choose.** The candidate with the best value of four fixed weights on the
   relaxed energy (capped at 50 kcal/mol above the lowest) and three of the
   scoring terms (the packer's χ1 and χ2 densities and a backbone prior).

The result is the asparagine's amide, the fourteen heavy atoms of the GlcNAc,
and the neighbours' side chains as relaxed with them. It also says how many
of the five relaxed candidates end within 1 Å of the chosen sugar.

`--keep-side-chains` (option `repack_pocket: false`) scores the candidates
against the structure's own side chains instead of the packed ones. It was not
benchmarked.

## The packer

`reglyco-packer` is LigandMPNN's side-chain packer
(`ligandmpnn_sc_v_32_002_16`, MIT licence) written in plain Rust: no ONNX and
no machine-learning runtime, so the same code runs natively and in the
browser. The weights are a 14 MB safetensors file written by GlycoRepack's
`export/export_packer.py`; they are not in this repository but are an asset of
its release `packer-weights-v1` (the address is in
`crates/reglyco-packer/weights.json`, with the SHA-256 they are pinned by), and
`scripts/build-browser-release.sh` puts the file named by
`REGLYCO_PACKER_WEIGHTS` into the browser release (`packer/`,
`manifest.artifacts.packer`) after checking it against the pin.

Against LigandMPNN itself on a 239-residue pocket, with and without a GlcNAc
as ligand context: the encoder's states agree to 3e-5, the mixture means to
5e-6 rad, the logits to 2e-5 and the built atoms to 1e-5 Å
(`crates/reglyco-packer/tests/parity.rs`, run with `REGLYCO_PACKER_DIR`).

One thing differs by design. The pipeline draws sixteen packings at random
and keeps the one with the best likelihood; this crate takes the likeliest
rotamer at each step, so the same input always gives the same answer.

## Where the numbers come from

The protocol and its constants are "Mode A" of GlycoRepack, fixed there on
development data before it was run once on a locked set of structures
released after 2024. This is a port of that pipeline to Rust. The two were
compared on the pipeline's two open sets, scored as there: RMSD of the first
sugar's fourteen heavy atoms to the PDB-wide refit of the deposited glycan,
from the deposited backbone with every side chain repacked.

**157 sites released after AlphaFold 3's training cut-off** (49 sequence
clusters; means and percentages weighted by cluster, as in the pipeline's
table):

| | mean (Å) | median (Å) | under 2 Å (%) | χ1 well right (%) | severe clash (%) |
|---|---|---|---|---|---|
| AlphaFold 3 co-fold | 2.027 | 1.276 | 71.4 | | 14.6 |
| Python pipeline | 1.956 | 1.225 | 73.6 | 93.1 | 0.0 |
| this port | 1.908 | 1.174 | 74.8 | 95.0 | 0.0 |

**148 development sites** (one site, one vote):

| | mean (Å) | median (Å) | under 2 Å (%) | χ1 well right (%) | severe clash (%) |
|---|---|---|---|---|---|
| Python pipeline | 1.521 | 1.042 | 78.4 | 96.6 | 0.0 |
| this port | 1.693 | 1.177 | 76.4 | 95.3 | 0.0 |

All 157 and all 148 sites are placed. On the 157 the two are level: site by
site the port's RMSD is 0.04 Å lower on average (95% interval −0.21 to +0.11),
and the two final first sugars lie a median 0.40 Å apart. On the development
sites the port's mean is 0.17 Å higher (−0.01 to +0.37; median difference
0.07 Å), with the final sugars a median 0.46 Å apart. Two things separate that
comparison from a like-for-like one: the pipeline's four weights were fitted
on these 148 sites with its own packing (its cross-validated mean there is
1.57 Å), and the packings differ, random best-of-sixteen there and the
likeliest rotamer here, so the Stage-1 best pose is the same at 90 of the 148
sites (124 of the 157). Where the Stage-1 best is the same, the two agree
(1.50 against 1.56 Å on the development sites, 1.72 against 1.73 Å on the
157).

No placed sugar has a severe clash, an amide more than 15° from planar or a
ring off the chair. A site takes about 30 to 70 s on four threads
(`parity/place_run.py` and `parity/place_compare.py` in GlycoRepack rerun the
comparison).

## The four weights were refitted on this port's packing, and kept

The weights of step 4 were fitted in the pipeline, on its own packing of the
148 development sites. Refitting them the same way on this port's packing
(listwise fit to the relaxed poses' RMSD, five-fold cross-validation by
sequence cluster with the pipeline's folds) does not help:

| 148 development sites | mean (Å) | median (Å) | under 2 Å (%) |
|---|---|---|---|
| first candidate, relaxed (no choice) | 2.103 | 1.404 | 66.2 |
| frozen weights | 1.693 | 1.177 | 76.4 |
| refit, held out | 1.808 | 1.307 | 70.9 |
| refit on all 148, in sample | 1.717 | 1.220 | 74.3 |
| best of the five | 1.056 | 0.848 | 92.6 |

Held out, the refit is 0.12 Å worse than the frozen weights (95% interval
−0.01 to +0.25), and on the 157 sites the weights refitted on all 148 give
1.937 Å against 1.908 Å (difference +0.01, −0.07 to +0.11). The frozen
weights stay. The distance to the pipeline on the development sites is
therefore not in the weights; what is left is the choice itself, which picks
well short of the best of the five on either packing.

Each candidate in `placement.json` carries its three terms and its relaxed
sugar, which is what the refit reads (`parity/place_refit.py` in GlycoRepack).

## Limits

- Asparagine and GlcNAc only. Other attachment sites are built as before.
- It needs the backbone to be right. On AlphaFold 3 backbones without the
  sugar the pipeline did worse than AlphaFold 3's own co-fold (2.61 against
  1.80 Å on 126 sites); a co-folded model is better served by Repair, which
  keeps its pose.
- On the locked set the pipeline is level with AlphaFold 3 for the first
  sugar, not ahead of it (mean 2.107 against 2.260 Å, median 1.509 against
  1.291 Å, 64% against 72% under 2 Å, 240 sites), with no severe clashes
  against 9.5%. The choice among the relaxed candidates is the weak step: the
  best of the five is picked about one time in three.
- Sites are placed one after another, each seeing the side chains the earlier
  ones moved but not their sugars.
