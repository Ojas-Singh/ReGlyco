# GlycoFlow-Tree in `glycoflow-core`

`glycoflow_core::tree` samples conformers of a glycan from its GLYCAM sequence with GlycoFlow-Tree, the ensemble and probability model: an autoregressive model
of the glycan's internal coordinates along its sugar tree. It is a port of `glycoflow/tree.py` and
`glycoflow/tree_deploy.py` (mixture head only) and is tested against them. GlycoFlow, the guidable flow model used for fitting (`model`, `sampler`),
is untouched; `ModelKind::of_json(glycoflow.json)` tells the two apart (`"kind": "tree"` is GlycoFlow-Tree, no `kind` is GlycoFlow).
In the GlycoFlow repository and its benchmarks the two are still called v9 (tree) and v8 (flow).

## What a conformer is

One value per *slot*. For every sugar: its ring pucker (Cremer-Pople vector, three components, two for a furanose), the
torsions of the linkage to its parent (phi, psi, omega), the bridge angle C1-O-Cx of that linkage, and its own side
torsions that move heavy atoms. Sugars are placed in breadth-first order from the reducing end. A sugar's slots are drawn
from mixture densities (von Mises for a torsion, Gaussian for an angle or a pucker component) conditioned on the topology
and on the realised 3D arrangement of the sugars already placed (relative ring frames, ring-ring distances), and each slot
on the slots before it. The coordinates are rebuilt from a rigid template (the residue library's build of the sequence)
with the pucker, bridge-angle and torsion setters, the heavy atoms are relaxed, and, on request, the polar hydrogens are
put back.

**The relaxation** (300 Adam steps, lr 0.02, heavy atoms only) keeps every heavy-atom distance up to three bonds apart, or
within a residue, near its value in the sampled conformer (restraint weight 100 up to two bonds, 30 beyond), and pushes
every heavy pair three or more bonds apart, in the same residue or not, out of overlap: a pair closer than the sum of its two
van der Waals radii minus 0.45 A costs `100 * (floor - d)^2`. The radii are `quality::vdw_radius` and the margin is
`quality::TARGET` (the validity check's repair target, its hard limit 0.6 A minus 0.15), so the relaxation aims every pair
the validity check looks at at an overlap the check accepts. (The first version pushed pairs four or more bonds apart in
different residues beyond 2.8 A; with that, 32% of the relaxed conformers of large glycans still failed the check.)

## Modules

| file | role | Python reference |
|---|---|---|
| `tree/meta.rs` | `glycoflow.json` (`TreeMeta`, config, constants, relaxation settings) | `TreeConfig`, module constants |
| `tree/tables.rs` | sugar tree, slot tables | `tree_tables` |
| `tree/flank.rs` | flanking-angle table of the rigid template (`flank_table.json`) | `flank.py` |
| `tree/net.rs` | weights (safetensors by parameter name), topology encoder | `TreeNet.encode`, `cart.TrunkBlock` |
| `tree/place.rs` | placement loop: content stream, query stream, slot head, with a cache of the placed sugars' keys and values | `tree.sample`, `TreeNet.decode`, `slot_params` |
| `tree/draw.rs` | mixture draws, one random stream per conformer | `mixture_sample` |
| `tree/geom.rs` | bridge angles, `slot_values`, `rebuild`, pair features | `tree.slot_values`, `rebuild`, `geo_features`, `geometry.set_angles` |
| `tree/relax.rs` | Adam relaxation, analytic gradient, neighbour list with per-pair floors | `tree_deploy.polish`, `scripts/tree_polish.py --vdw-margin` |
| `tree/hydrogens.rs` | polar hydrogens | `tree_deploy.place_hydrogens` |
| `tree/nn.rs` | matrix product (NEON / simd128 / portable), layer norm, softmax, attention | |

The decoder does not recompute the placed sugars: what a placed sugar contributes (its content token at every layer and
what the query stream reads of it) never changes, so a step computes one content token and one query token per conformer
instead of the whole decoder, and the topology encoder runs once per glycan for all conformers. The conformers of a batch
go through every matrix product together; every output element is the same sequence of operations whatever the batch, so
a conformer's result does not depend on which others share its batch.

## GlycoFlow-Tree v13 in the engine

The v13 model (the preprint and release checkpoints of the final training, `--atom-graph --graph-dim 128 --graph-layers 6
--no-res-tokens`) differs from the v9 release in three places, all of them in the files of the model directory and in
`glycoflow-core` only (the Rust API is unchanged):

* **The atom graph** (`tree/graph.rs`, `net.rs`, `TreeTables::{chir, link_atom, slot_atom, slot_atom_ok}`). A message-passing network over
  the bond graph of the built glycan (hydrogens included) gives every atom a state from its element, atom name, ring flag and the
  tetrahedral sense of its carbon (the sign of the volume of the first three heavy neighbours, ring neighbours first, then by element and
  name; 0 below 1.2 A^3: `tables::chirality_tags`, computed from the library template of the sequence). Six residual layers of width 128,
  two edge types (a bond inside a sugar, a bond across a glycosidic link). The states are computed once per glycan, at `prepare`, and feed
  the topology encoder at three places: the mean of a sugar's atoms joins its token, the states of the two atoms of its bond to the parent join
  it too, and the states of the (up to four) atoms of every slot are added to the slot's identity. The placement loop, the decoder and the
  cost per conformer are those of v9. `use_res_tokens: false` drops the residue-type and link-code embeddings (the sugar token pools the
  element, name and ring-flag embeddings of its atoms only); the model then knows a sugar through its atoms alone, which is what lets it
  place a linkage type it was never trained on.
* **The shape-preserving relaxation** (`relax::relax_shape`, `glycoflow.json` `relax`). The relaxation of `relax` above plus an elastic
  restraint on every ring-centroid distance below 12 A towards its value in the sampled conformer (weight 10), floors per pair class at the
  contact walls of the MD ensembles instead of the van der Waals floor (C..C 3.4, C..O/N 3.0, donor-donor 2.6, donor-acceptor 2.55,
  acceptor-acceptor 2.85 A, for heavy atoms of different residues at least four bonds and two glycosidic linkages apart), and a Gaussian well
  (depth 2, centre 2.85 A, width 0.25 A) on the donor-involving O / N pairs, 600 steps. The compact states of a glycan (a sugar folded back onto
  its own arm) keep their weight: the fold-back loss of the relaxation on G45598BE falls from 3.7 to 1.1 points. It is the default when the
  model directory has the `relax` block (`RelaxMode::Auto`); `TreeModel::set_relaxation(RelaxMode::Legacy)` gives the v9 relaxation.
  A donor is a heavy O or N atom that carries a hydrogen in the built structure, so the structure must be built with its hydroxyl hydrogens
  (the v2 library does that).
* **Flanking-angle table, format 2** (`flank.rs`). Every context also holds the mean bridge angle C1'-O-Cx (`bridge_mean`), which a sampler
  without a bridge-angle slot (GlycoFlow) takes for its template (`FlankPlan::apply_bridge`; GlycoFlow-Tree samples the angle and does
  not use it), and the file holds the number of training glycans of every linkage type (`support`, the level-a counts): `link_support`
  returns, per sugar, the count, the label and the flag (`unseen` 0, `rare` below 5, `ok`; `unknown` for a linkage the table cannot match).
  A table is bound to its weights by `source.weights_sha256`. The reader still reads format 1.

**Populations** (`tree/populations.rs`, the port of `glycoflow/tree/basins.py`; `TreeModel::populations`, `TreeModel::state_masses`). A
probability must be a mass: the fraction of the draws in a *linkage state* (the Voronoi cells of the linkage's torsions, centres from the
peaks of the smoothed histogram holding at least 3 % of the draws) or in a *shape basin* (k-means on the ring-centroid distances, k = min(5,
sugars)). Linkage states are estimated by nested Rao-Blackwellisation: the decoder context of every sugar of every draw is taken from one
teacher-forced pass in the sampler's order, then the linkage's own slots are re-drawn `m` times (default 8) given that context and the draw's
earlier slots, and the last multi-cell torsion enters by the exact mass of its cells under the von Mises mixture at that point (48-node
Gauss-Legendre quadrature). The estimate is unbiased and has about a twelfth of the variance of counting at the same number of draws (the
study: 512 draws reach the pass share that counting reaches with 2,048); shape basins have no cheaper estimator and are counted, with Jeffreys
intervals. The result carries the support flag of every linkage (`unseen`, `rare`, `ok`, `unknown`; from the flanking-angle table) and
sentences for the linkages the training set does not cover, the basin of each relaxed conformer when the ensemble holds the heavy atoms,
and `dG` of the shape basins in kcal/mol relative to the largest. Populations are those of the raw draws on the sampler's template, not
Boltzmann weights. Not ported: the typicality levels (the slot-wise highest-density tails) and the sharpness calibration of unseen linkages
(`calibration.py`; the Python reference is the specification).

`TreeEnsemble::log_q` is the log density of each draw under the sampler (nats; the slot values are the variables, flat measure in radians
and standard units: it is not the density of the relaxed Cartesian conformer) and `slot_nll` the contribution of every slot;
`TreeModel::slot_nll` scores given slot values the same way. `TreeModel::info()` reports the atom graph, the relaxation and the table.

The exporter is `scripts/tree/export_rust.py` of the GlycoFlow `v13-rust` branch (it now exports atom-graph checkpoints, writes
`flank_table.json` with `--flank-table`, and the fixtures of the tests below with `--fixtures`); `scripts/tree/export_rust_flank.py` writes the
flank fixtures. The weights, the residue library and the flanking-angle table of a model are a set built from one training set; the residue
library is the regularised library v2 (`scripts/data/md_geometry.py` and `regularise_library.py --md`) of that training set.

## Using it

```rust
use glycoflow_core::tree::{TreeModel, TreeOptions};
use glycoflow_core::ResidueLibrary;

let lib = ResidueLibrary::from_json_slice(&std::fs::read("model/residue_library.json")?)?;
let model = TreeModel::load(&std::fs::read("model/glycoflow.safetensors")?, &std::fs::read_to_string("model/glycoflow.json")?)?;
let built = lib.build("DGalpb1-4DGlcpNAcb1-OH", None)?;
let ens = model.sample(&built, 64, 0, &TreeOptions::default())?; // 64 conformers, seed 0, heavy atoms, relaxed
let x = ens.conformer(0);                                         // atoms ens.atoms of `built`
```

* `TreeOptions { polish, polish_steps, hydrogens, start, count }`: relaxation (default on, 300 steps), polar hydrogens
  (default off), and the slice `start .. start + count` of the `n` conformers (`count == 0`: all from `start`).
* Conformer `i` of a run uses its own random stream `(seed, i)`: any split of a run into slices, over calls, workers or
  threads, gives bit-identical conformers.
* `TreeModel::prepare` / `sample_prepared` keep the tables and the encoder's output for repeated calls (slices of a run).
* With the `parallel` feature the batches go to rayon threads; `default-features = false` (the browser build) runs on the
  calling thread. Batches are 8 to 128 conformers (fewer for a glycan whose cache would exceed about 64 MB).
* `examples/tree_sample.rs`: `cargo run --release --example tree_sample -- --model DIR --sequence GLYCAM --n 64 --seed 0
  [--hydrogens] [--no-polish] --out out.pdb`; `--bench` prints the milliseconds per conformer of the network, the
  relaxation and the hydrogens, and the peak memory.

## The flanking-angle table of the template

The slots carry puckers, bridge angles and torsions; everything else comes from the rigid template, and a template is one
snapshot: the bond angles that flank each glycosidic bridge are about 3 degrees (one thermal standard deviation) off the MD
mean, and accumulated along the tree they are the largest part of what separates a rebuilt conformer from MD. With the table
(`flank_table.json`, built from the 859 training glycans: 5,063 linkages, 2,684 contexts) those angles of the template are
set, before sampling, to the mean of the linkage's context, and every slot value of the template is given back. The model
with the table is GlycoFlow-Tree as released ("v9 release + flanking-angle table" in the GlycoFlow benchmarks), the Python `tree_generate.py --seq-template --flank`.

* The angles of a bridge (4 plus the chain atoms): x1, x2 at the anomeric carbon C1' (between the glycosidic O and its two
  ring neighbours, in atom-name order), one angle at each chain atom from the glycosidic O down to the acceptor's ring (a
  6-position, Neu5Ac 8- and 9-position), y1, y2 at the acceptor's first ring atom (the same as x). Each is set by a rigid
  rotation of one side of a bond about the atom that holds the angle; the chirality side of every centre is the input's. All
  two-angle operations of all linkages (x then y, in sugar order) come first, then the chain angles, then the input's bridge
  angles and all its heavy torsions are restored (`FlankPlan::apply`, float64, as the Python).
* The context of a linkage, finest first, until a level holds it: **d** donor (monosaccharide and anomer), its anomeric C, the
  acceptor's position and sugar, the acceptor's other substituents and the donor's substituents, and the acceptor's own link;
  **c** without the acceptor's link; **b** without the donor's substituents; **a** donor, anomeric C, position, acceptor;
  **e** donor, anomeric C, position and whether the linkage has an omega torsion; **f** anomeric C, position and omega. The
  number of chain atoms is part of every context. A linkage that no level holds keeps the template's angles; a glycan with no
  linkage is unchanged.
* The file (`scripts/export_flank_table.py` writes it from the pickle, deterministically): `kind`, `version` (1), `source`
  (pickle name and SHA-256, training set), `counts` per level, `code_table` (residue code -> monosaccharide, anomer) and per
  level the rows `[context text, chain atoms, training glycans, linkages, mean angles in degrees]`. The context text is the
  nested tuple of the Python key written as `(a,b)`, sets as `{a,b}` (members sorted as text), booleans as `T`/`F`;
  `flank::linkage_keys` writes the same text from a glycan.
* Use: `TreeModel::load_with_flank(weights, glycoflow.json, Some(flank_table.json text))`; `TreeModel::load` has no table and
  samples from the plain template as before, and `prepare_with(built, false)` does the same on a model that has one.
  `TreeGlycan::flank` says which level gave each linkage's angles; `TreeModel::info()` reports whether the table is in use
  (`"flank_table": null` or its version, training glycans, linkages and contexts per level). `examples/tree_sample.rs` reads
  `flank_table.json` from the model directory unless `--no-flank` is given. The weights, `glycoflow.json` and the library are
  the same files with or without the table.

## Model directory

`scripts/export_tree_rust.py` (in the GlycoFlow worktree that holds the tree model) writes

| file | content |
|---|---|
| `glycoflow.safetensors` | float32 (F16 and BF16 are also read), PyTorch parameter names, only the parameters the mixture head uses; the encoder blocks' `ada.weight` is dropped (their time embedding is zero, so `ada` is its bias) |
| `glycoflow.json` | `kind: "tree"`, `config` (the checkpoint's `TreeConfig`), `vocab`, `elements`, `constants` (bridge-angle mean and scale, pucker scale, radial-basis settings, clamps), `polish` (steps 300, lr 0.02, w_rep 100, `vdw_margin` 0.45 and the `radii` it was exported with, restraint weights 100 / 30, bond counts 2 / 3 / 3 for near, restrained and repelled pairs; the loader refuses radii that differ from `quality::vdw_radius` and a directory with the earlier `floor` setting), `library` (file name and SHA-256), `source` |
| `residue_library.json` | the residue library: the template of a sequence comes from it, so model and library are a matched pair (as for GlycoFlow). The released directory pairs the unchanged weights with residue library v2 (templates at MD-mean bond lengths and 1-3 distances, SHA-256 79a4ff73...), the library GlycoFlow uses since model revision 4fc11cd; `glycoflow.json`'s `library` field still names the training library. The parity fixtures in `tests/` are exported with the library they are run against |
| `flank_table.json` | optional: the flanking-angle table of the template (above); without it the model samples from the plain template |

```bash
cd /home/ojas/GlycoFlow-runs/v9final   # or any checkout with glycoflow/tree.py and glycoflow/tree_deploy.py
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /home/ojas/GlycoFlow/.venv/bin/python scripts/export_tree_rust.py \
    --checkpoint models/v9_release/ema_stepNNNNNNN.pt --out /path/to/model [--library residue_library_all.json] [--fixtures]
```

The library is `--library`, else `residue_library.json` beside the checkpoint, else the training data directory of the
run's `args.json` (`residue_library_all.json` for an `all_data` run). The exporter checks that the library and the model's
vocabulary agree about hydrogens. The weights and the library are the licensed model: never commit them.

## Tests

The tests are `#[ignore]`d and read the exporter's output:

```bash
GLYCOFLOW_TREE_DIR=/path/to/model CARGO_TARGET_DIR=~/scratch/gf9rust-target \
  cargo test --release -p glycoflow-core --test tree_parity -- --ignored --nocapture
cargo test --release -p glycoflow-core --lib tree     # kernels, von Mises sampler, streams (no data needed)
```

| test | what it checks |
|---|---|
| `tables_match_python` | the integer tables (sugar tree, slots, rings and their substituents, tokens, ranks) are equal on ten glycans (disaccharide, branched N-glycan core, 12-sugar sialylated biantennary, furanoses, sulfates, two GAG tetrasaccharides, 1-6 linkages, Man8) |
| `encoder_matches_python` | encoder outputs (sugar tokens, pair track, slot identities) |
| `geometry_matches_python` | pair features, `slot_values`, `rebuild` (against Python float32, and both against a float64 rebuild) |
| `teacher_forced_matches_python` | mixture parameters of a teacher-forced pass, breadth-first and a random placement order |
| `replay_matches_python` | a full sampled conformer replayed with the recorded draws: parameters at every (sugar, slot) and the final coordinates |
| `relaxation_matches_python` | restrained and repelled pair lists and floors, 5 relaxation steps, 300-step energies and clashes; the exported margin is `quality::TARGET` |
| `relaxation_leaves_no_more_rejected_conformers_than_python` | the crate's own validity check (`quality::Checker`) rejects no more of 128 relaxed conformers than Python's check does on the Python relaxation of the same inputs, heavy atoms only and with the hydrogens re-placed |
| `hydrogens_match_python` | hydrogen frames and re-placed coordinates |
| `hydrogen_bonds_keep_their_length` | every X-H bond within 0.01 A of the template's in sampled ensembles |
| `ensemble_statistics_match_python` | a 256-conformer Rust ensemble against 256-conformer Python ensembles: per-torsion circular W1, angle and pucker W1, linkage-state populations, with the noise floor from Rust-Rust pairs |
| `a_slice_of_a_run_is_that_slice_of_the_run` | slices and batch sizes give bit-identical conformers |

```bash
# the flanking-angle table (python with numpy; the pickle is glycoflow/resources/flank_table_train.pkl of the GlycoFlow worktree)
python crates/glycoflow-core/scripts/export_flank_table.py --table flank_table_train.pkl --out /path/to/model/flank_table.json
# its parity fixtures (23 glycans) and the test
PYTHONPATH=<GlycoFlow worktree> CUDA_VISIBLE_DEVICES="" python crates/glycoflow-core/scripts/export_flank_fixtures.py \
    --checkpoint models/v9_release/ema_step0150000.pt --library /path/to/model/residue_library.json \
    --table flank_table_train.pkl --out /path/to/model/flank_fixtures
python crates/glycoflow-core/scripts/export_flank_scan.py --library /path/to/model/residue_library.json \
    --table flank_table_train.pkl --index data/md_allatom_v7/index.json --keys keys_new32.txt \
    --out /path/to/model/flank_fixtures/scan_levels.json   # the levels of 6,053 linkages, for the long test below
GLYCOFLOW_TREE_DIR=/path/to/model GLYCOFLOW_FLANK_FIXTURES=/path/to/model/flank_fixtures \
  cargo test --release -p glycoflow-core --test tree_flank_parity -- --ignored --nocapture
```

| test (`tests/tree_flank_parity.rs`) | what it checks |
|---|---|
| `the_table_is_the_pickles` | the file's contexts per level (1,199 / 808 / 373 / 208 / 84 / 12), training set, and that the model reports the table |
| `template_after_the_table_matches_python` | on 23 glycans (high mannose, complex N-glycans with core fucose and a bisecting GlcNAc, O-glycans, GAGs, sialic acids with one to three chain atoms, furanoses, every level of the back-off and a linkage with no usable context): the plain build, the template after the table (f32, <= 1e-4 A) and the float64 operations (<= 1e-9 A) equal Python's; level, training glycans, chain atoms and the six context texts of every linkage are equal; the flanking angles equal the table's afterwards |
| `levels_match_python_on_a_thousand_glycans` | level, chain atoms and training glycans of 6,045 linkages of 1,031 glycans (the 1,001 of the v7 data set and 32 new ones) equal Python's |
| `replay_on_the_flanked_template_matches_python` | recorded draws replayed on the flanked template: mixture parameters (1e-4) and unrelaxed coordinates (1e-3 A) equal Python's |
| `the_table_changes_the_angles_and_keeps_the_slots` | every slot value and bond length of the plain template is kept |
| `a_glycan_without_a_usable_context_keeps_its_template`, `sampling_with_the_table_is_deterministic_and_slice_independent` | no context -> unchanged; a slice of a run is that slice with the table too |
| `the_table_costs_little_to_prepare` | 0.3 ms per glycan on the 11- and 12-sugar glycans (the network's encoder is 12-15 ms), nothing per conformer |

**Ensembles with the table, Rust against Python** (256 relaxed conformers each, three glycans of the benchmark's 32 new ones: a
tetrasaccharide with back-off levels d, b, c; a heparin pentasaccharide; a 12-sugar high-mannose glycan; the Python is the
`tree_generate.py --seq-template --flank` sampler, `scripts/flank_ensemble_python.py`; the Rust is `examples/tree_sample.rs`;
`scripts/flank_ensemble_compare.py`). Circular Wasserstein-1 distance of the glycosidic torsions, mean over torsions (degrees),
radius of gyration and ensemble-mean bonded angles (all 83 / 115 / 223 heavy-atom angles of the three glycans):

| | torsion W1, Rust vs Python | Python vs Python (noise) | table effect on torsion W1 | Rg (A): Rust / Python / Python without table | bonded-angle means, Rust vs Python (rms / max deg) | Python vs Python | table effect (rms / max deg) |
|---|---|---|---|---|---|---|---|
| tetrasaccharide | 2.1 / 2.9 | 2.8 | 2.7 | 6.80 / 6.81 / 6.79 | 0.14 / 0.45 | 0.13 / 0.43 | 0.91 / 4.19 |
| pentasaccharide (heparin) | 2.9 / 2.2 | 2.7 | 2.3 | 7.53 / 7.49 / 7.44 | 0.11 / 0.42 | 0.12 / 0.41 | 1.00 / 5.98 |
| 12 sugars | 3.0 / 2.8 | 3.0 | 3.0 | 8.70 / 8.71 / 8.84 | 0.16 / 0.58 | 0.16 / 0.65 | 1.08 / 5.58 |

(Rust against two independent Python ensembles; at 256 conformers the marginals of single torsions are not resolved by the
table, the angles it sets and the size of the larger glycan are.)

## Validity of the relaxed conformers

Share of 128 sampled conformers (development checkpoint) that the validity check rejects (a bond more than 0.2 A off, or a
heavy-atom van der Waals overlap above 0.6 A between atoms three or more bonds apart), before the relaxation and after it,
Python's check on Python's relaxation against the crate's `quality::Checker` on the Rust relaxation of the same inputs.
The hydrogens are not in the check, so re-placing them changes nothing (checked).

| glycan | heavy atoms | unrelaxed | relaxed, Python | relaxed, Rust | with hydrogens re-placed, Python / Rust |
|---|---|---|---|---|---|
| lacnac | 26 | 0.039 | 0.000 | 0.000 | 0.000 / 0.000 |
| core_man3 | 62 | 0.070 | 0.000 | 0.000 | 0.000 / 0.000 |
| sialyl_biantennary (12 sugars) | 162 | 0.836 | 0.062 | 0.062 | 0.062 / 0.062 |
| araf4 | 37 | 0.078 | 0.000 | 0.000 | 0.000 / 0.000 |
| sulfated | 31 | 0.312 | 0.000 | 0.000 | 0.000 / 0.000 |
| sulfated_3s | 30 | 0.156 | 0.000 | 0.000 | 0.000 / 0.000 |
| gag_cs | 61 | 0.242 | 0.000 | 0.000 | 0.000 / 0.000 |
| gag_hep | 71 | 0.789 | 0.086 | 0.086 | 0.086 / 0.086 |
| gal16 | 26 | 0.008 | 0.000 | 0.000 | 0.000 / 0.000 |
| man8 (10 sugars) | 117 | 0.422 | 0.000 | 0.000 | 0.000 / 0.000 |
| all ten | | | 0.0148 | 0.0148 | |

## Speed and memory

Measured on the DGX Spark (one Cortex-X925 core, `taskset -c 19`, `RAYON_NUM_THREADS=1`) with the development checkpoint,
128 conformers, release build, while a training job was running on the GPU and the CPU cores around it. Milliseconds per
conformer (`examples/tree_sample.rs --bench`):

| glycan | network | relaxation (300 steps) | hydrogens |
|---|---|---|---|
| 5 sugars, 62 heavy atoms | 4.4 | 0.36 | 0.001 |
| 10 sugars, 117 heavy atoms | 9.1 | 0.68 | 0.001 |
| 12 sugars, 162 heavy atoms | 11.5 | 1.09 | 0.001 |

**v13 (atom graph, shape-preserving relaxation).** Same machine and method (one core, 128 conformers, three runs each, `taskset -c 19`, the
machine shared with other jobs), preprint checkpoint with its own library and flanking-angle table, against the v9 development model above:

| glycan | prepare once (tables, encoder), v9 -> v13 | network per conformer, v9 -> v13 | relaxation per conformer: v9 300 steps, v13 R5 600 steps |
|---|---|---|---|
| 5 sugars, 62 heavy atoms | 2.7 -> 4.7 ms | 3.4 -> 3.5 ms | 0.38 -> 0.87 ms |
| 10 sugars, 117 heavy atoms | 5.5 -> 11.5 ms | 7.1 -> 8.0 ms | 0.72 -> 1.91 ms |
| 12 sugars, 162 heavy atoms | 8.0 -> 12.8 ms | 9.8 -> 9.5 ms | 1.12 -> 2.78 ms |

The atom graph costs once per glycan (a six-layer pass over the atoms, 2 to 5 ms), nothing per conformer; the shape-preserving relaxation
costs 2.3 to 2.5 times the 300-step one (twice the steps, plus the centroid and well terms). The wasm32 + simd128 build under node 22, one core,
128 conformers, without / with the relaxation: 5 sugars 9.0 / 10.2 ms (v9: 8.9 / 9.4), 10 sugars 16.5 / 20.8 ms (16.2 / 18.6), 12 sugars
21.4 / 27.0 ms (20.3 / 24.0); the heap is 258 MB after loading (248 MB). Populations of 256 draws (nested RB, m = 8, one thread, not parallelised): 2.0 s for the 5-sugar glycan
(sampling the 256 conformers, unrelaxed: 0.8 s) and 5.1 s for the 12-sugar glycan (2.3 s), about 2.4 times the sampling: one teacher-forced pass for the
decoder contexts, then the re-draws of every linkage's slots. For the same accuracy counting needs about eight times the draws.

With 8 threads (`RAYON_NUM_THREADS=8`, cores 5-9 and 15-17) 64 conformers of the 10-sugar glycan, relaxed, take 0.19 to 0.20 s and
256 take 0.41 s. The batch matters because the weights (128 MB) come from main memory once per batch: for the
10-sugar glycan the network costs 16.8 ms per conformer in a run of 16, 11.3 ms in a run of 32, 10.3 ms of 64 and
9.2 ms of 128 (the largest batch). Memory: 129 MB with the model loaded; sampling 128 conformers of the 12-sugar glycan peaks at 195 MB;
loading peaks at about 250 MB (the weights file and the packed copy exist together; the safetensors bytes are converted
one tensor at a time, so no third copy is made).

wasm32 + simd128 (`--no-default-features`, `RUSTFLAGS="-C target-feature=+simd128 --cfg getrandom_backend=\"wasm_js\""`):
builds, and the sampler was run in node 22 (V8, one thread, pinned to the same core), 256 conformers: 8.6 / 17.5 / 22.7 ms
per conformer without the relaxation and 9.2 / 18.6 / 24.3 ms with it (5 / 10 / 12 sugars), so the relaxation costs about
0.57 / 1.1 / 1.6 ms per conformer there. The wasm heap is 248 MB after loading (it does not shrink). On the 5-sugar
glycan the 16 conformers of one seed equal the native ones to within 3.6e-3 A (the wasm product has no fused
multiply-add, and the relaxation amplifies rounding).

No path the bindings can reach uses `std::time`, threads or the filesystem: the only `Instant` calls of the crate are in
`#[cfg(test)]` benchmark modules and in `examples/tree_sample.rs`, and the wasm binary of the sampler contains no time import
or "time not implemented" panic string. Without the `parallel` feature nothing uses rayon.

## Differences from the Python reference

* Only the breadth-first placement order is built into the tables (the Python tables also hold 31 random orders used in
  training; the loop accepts any parent-before-child order, which the teacher-forced test uses).
* The decoder is incremental (see above) and the topology encoder's time-embedding path is folded into constants; both are
  the same function up to float rounding.
* `erf` in the GELU is the rational approximation of Eigen/XLA (error about 7e-7) on native targets; the wasm build keeps the
  bit-exact `vmath` GELU. The matrix product accumulates in a fixed order.
* The relaxation is the definition above in both languages. In Python it is `tree_deploy.polish` (the function of `scripts/tree_polish.py`); the Rust neighbour list is exact, because it is rebuilt before any atom has moved by half its skin (1.5 A).
* Rebuilt coordinates differ from Python float32 by up to 3e-4 A on a 12-sugar glycan; both are within 1.5e-4 A of a float64
  rebuild (float32 noise accumulated along the tree).
* The random numbers are the crate's `SplitMix64` (the Python run uses torch's generator), so a seed does not give the same
  conformers in the two; the distribution is what is tested, and a replay with recorded draws is what pins the arithmetic.
