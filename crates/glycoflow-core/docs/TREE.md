# The v9 tree model in `glycoflow-core`

`glycoflow_core::tree` samples conformers of a glycan from its GLYCAM sequence with the v9 model: an autoregressive model
of the glycan's internal coordinates along its sugar tree. It is a port of `glycoflow/tree.py` and
`glycoflow/tree_deploy.py` (mixture head only) and is tested against them. The v8 flow model (`model`, `sampler`) is
untouched; `ModelKind::of_json(glycoflow.json)` tells the two apart (`"kind": "tree"` is v9, no `kind` is v8).

## What a conformer is

One value per *slot*. For every sugar: its ring pucker (Cremer-Pople vector, three components, two for a furanose), the
torsions of the linkage to its parent (phi, psi, omega), the bridge angle C1-O-Cx of that linkage, and its own side
torsions that move heavy atoms. Sugars are placed in breadth-first order from the reducing end. A sugar's slots are drawn
from mixture densities (von Mises for a torsion, Gaussian for an angle or a pucker component) conditioned on the topology
and on the realised 3D arrangement of the sugars already placed (relative ring frames, ring-ring distances), and each slot
on the slots before it. The coordinates are rebuilt from a rigid template (the residue library's build of the sequence)
with the pucker, bridge-angle and torsion setters, the heavy atoms are relaxed, and, on request, the polar hydrogens are
put back.

## Modules

| file | role | Python reference |
|---|---|---|
| `tree/meta.rs` | `glycoflow.json` (`TreeMeta`, config, constants, relaxation settings) | `TreeConfig`, module constants |
| `tree/tables.rs` | sugar tree, slot tables | `tree_tables` |
| `tree/net.rs` | weights (safetensors by parameter name), topology encoder | `TreeNet.encode`, `cart.TrunkBlock` |
| `tree/place.rs` | placement loop: content stream, query stream, slot head, with a cache of the placed sugars' keys and values | `tree.sample`, `TreeNet.decode`, `slot_params` |
| `tree/draw.rs` | mixture draws, one random stream per conformer | `mixture_sample` |
| `tree/geom.rs` | bridge angles, `slot_values`, `rebuild`, pair features | `tree.slot_values`, `rebuild`, `geo_features`, `geometry.set_angles` |
| `tree/relax.rs` | Adam relaxation, analytic gradient, neighbour list | `tree_deploy.polish` |
| `tree/hydrogens.rs` | polar hydrogens | `tree_deploy.place_hydrogens` |
| `tree/nn.rs` | matrix product (NEON / simd128 / portable), layer norm, softmax, attention | |

The decoder does not recompute the placed sugars: what a placed sugar contributes (its content token at every layer and
what the query stream reads of it) never changes, so a step computes one content token and one query token per conformer
instead of the whole decoder, and the topology encoder runs once per glycan for all conformers. The conformers of a batch
go through every matrix product together; every output element is the same sequence of operations whatever the batch, so
a conformer's result does not depend on which others share its batch.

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

## Model directory

`scripts/export_tree_rust.py` (in the GlycoFlow worktree that holds the tree model) writes

| file | content |
|---|---|
| `glycoflow.safetensors` | float32 (F16 and BF16 are also read), PyTorch parameter names, only the parameters the mixture head uses; the encoder blocks' `ada.weight` is dropped (their time embedding is zero, so `ada` is its bias) |
| `glycoflow.json` | `kind: "tree"`, `config` (the checkpoint's `TreeConfig`), `vocab`, `elements`, `constants` (bridge-angle mean and scale, pucker scale, radial-basis settings, clamps), `polish` (steps 300, lr 0.02, w_rep 30, floor 2.8 A, restraint weights 100 / 30), `library` (file name and SHA-256), `source` |
| `residue_library.json` | the residue library the model was trained with: the template of a sequence comes from it, so model and library are a matched pair (as for v8) |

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
| `relaxation_matches_python` | pair lists, 5 relaxation steps, 300-step energies and clashes |
| `hydrogens_match_python` | hydrogen frames and re-placed coordinates |
| `hydrogen_bonds_keep_their_length` | every X-H bond within 0.01 A of the template's in sampled ensembles |
| `ensemble_statistics_match_python` | a 256-conformer Rust ensemble against 256-conformer Python ensembles: per-torsion circular W1, angle and pucker W1, linkage-state populations, with the noise floor from Rust-Rust pairs |
| `a_slice_of_a_run_is_that_slice_of_the_run` | slices and batch sizes give bit-identical conformers |

## Speed and memory

Measured on the DGX Spark (one Cortex-X925 core, `taskset -c 19`, `RAYON_NUM_THREADS=1`) with the development checkpoint,
128 conformers, release build, while a training job was running on the GPU and the CPU cores around it. Milliseconds per
conformer (`examples/tree_sample.rs --bench`):

| glycan | network | relaxation (300 steps) | hydrogens |
|---|---|---|---|
| 5 sugars, 62 heavy atoms | 4.6 | 0.33 | 0.001 |
| 10 sugars, 117 heavy atoms | 9.3 | 0.62 | 0.001 |
| 12 sugars, 162 heavy atoms | 11.8 | 1.0 | 0.002 |

With 8 threads (`RAYON_NUM_THREADS=8`, cores 5-9 and 15-17) 64 conformers of the 10-sugar glycan, relaxed, take 0.20 s and
256 take 0.41 s. The batch matters because the weights (128 MB) come from main memory once per batch: for the
10-sugar glycan the network costs 16.8 ms per conformer in a run of 16, 11.3 ms in a run of 32, 10.3 ms of 64 and
9.2 ms of 128 (the largest batch). Memory: 129 MB with the model loaded; sampling 128 conformers of the 12-sugar glycan peaks at 195 MB;
loading peaks at about 250 MB (the weights file and the packed copy exist together; the safetensors bytes are converted
one tensor at a time, so no third copy is made).

wasm32 + simd128 (`--no-default-features`, `RUSTFLAGS="-C target-feature=+simd128 --cfg getrandom_backend=\"wasm_js\""`):
builds, and the sampler was run in node 22 (V8, one thread, pinned to the same core), 64 conformers, relaxed: 11.2 ms
(5 sugars), 22.1 ms (10 sugars), 27.9 ms (12 sugars) per conformer; the wasm heap is 248 MB after loading (it does not
shrink). On the 5-sugar glycan the 16 conformers of one seed equal the native ones to within 2.2e-3 A (the wasm product has no fused
multiply-add, and the relaxation amplifies rounding).

## Differences from the Python reference

* Only the breadth-first placement order is built into the tables (the Python tables also hold 31 random orders used in
  training; the loop accepts any parent-before-child order, which the teacher-forced test uses).
* The decoder is incremental (see above) and the topology encoder's time-embedding path is folded into constants; both are
  the same function up to float rounding.
* `erf` in the GELU is the rational approximation of Eigen/XLA (error about 7e-7) on native targets; the wasm build keeps the
  bit-exact `vmath` GELU. The matrix product accumulates in a fixed order.
* Rebuilt coordinates differ from Python float32 by up to 3e-4 A on a 12-sugar glycan; both are within 1.5e-4 A of a float64
  rebuild (float32 noise accumulated along the tree).
* The random numbers are the crate's `SplitMix64` (the Python run uses torch's generator), so a seed does not give the same
  conformers in the two; the distribution is what is tested, and a replay with recorded draws is what pins the arithmetic.
