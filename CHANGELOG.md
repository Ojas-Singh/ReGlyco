# Changelog

## 0.2.4 - 2027-01-01

### GlycoFlow-FM A400 for density fitting

- Density fitting downloads the gated A400 checkpoint with its heavy-atom residue library and the matching training-set flanking-angle table.
- The flow jointly generates torsions, ring shapes and bridge angles for the local geometry templates. The density search guides torsions against those templates.
- Older GlycoFlow-FM exports can be selected with `--glycoflow-model`.

### GlycoFlow-AR v13 in `glycoflow-core`

- The v13 model (atom-graph encoder, no residue tokens): a message-passing network over the bond graph (element, atom name, ring flag,
  tetrahedral tag of each sp3 carbon) computed once per glycan and injected at the sugar token, the two atoms of each glycosidic bond and
  the atoms of each slot. A model directory of the v9 release loads and samples as before.
- The shape-preserving relaxation R5 (ring-centroid restraints, typed contact floors, donor-acceptor well, 600 steps) is the default of a
  model directory whose `glycoflow.json` has a `relax` block (`TreeModel::set_relaxation` chooses); `TreeModel::relax` takes exactly the
  steps it is given (the default is `relax_steps`), `relax_as` and `slot_nll` return a `Result`.
- Flanking-angle table format 2: bridge-angle means (`FlankPlan::apply_bridge`, for GlycoFlow) and the training support of every linkage type
  (`link_support`, flags unseen / rare / ok); format 1 is still read.
- `TreeEnsemble::log_q` / `slot_nll` (f64) and `TreeModel::populations`: nested Rao-Blackwell populations of the linkage states, k-means
  shape basins, support flags. `TreeEnsemble` has two new public fields; `TreeOptions` is unchanged.
- `docs/TREE.md`: the v13 sections, the parity numbers and the speed table.

### X-ray step after ReGlyco Fit

- `python/reglyco-xray-refine` (`reglyco-xray-refine`, [docs](docs/xray-refine.md)): the servalcat stage that refined the
  X-ray entries of the PDB-wide database, extracted as a named, versioned, tested step: glycan-only refinement against the
  deposited structure factors with ring and Asn-link restraints, the per-site choice between the fit and the refined deposit,
  reverts of a spoiled link or covalent geometry, B-factors beyond 3 A (B-only refinement) and the anchor-residue B rule for
  models without B-factors (cryo-EM too). Pins servalcat 0.4.142 and the CCP4 monomer library at 0af022bf.

### Repair of attached N-glycans

- `reglyco repair --input model.pdb --output dir`, and `options.repack` in a
  workflow request: the N-glycans a model has (a co-folded prediction, a
  deposit, a ReGlyco build) keep their pose and get their chemistry put
  right. Around each site the glycan, the asparagine's side chain and the
  side chains within 5 Å are minimized in OBC2 (ff14SB + GLYCAM06j) with
  every heavy atom tethered to its start and the Asn–GlcNAc amide restrained
  to planar. A Build with `repack` repairs what it built; `relax` with
  `repack` repairs the glycans of its input. `analysis.repack` lists, per
  site, clash overlap, amide planarity, the N–C1 bond and ring puckers before
  and after; `pre-repack.pdb` holds the coordinates before. The engine's
  capabilities report `repack`.
- This is the Rust port of GlycoRepack's "Mode B". On the 126 open benchmark
  sites it reproduces the reference pipeline (first sugars a median 0.010 Å
  apart; severe first-sugar clashes 14.9% → 0%, N–C1 1.353 → 1.433 Å) about
  ten times faster. `docs/repair.md` has the table and the limits.

### Placement of the first sugar (`reglyco-repack`)

- New crate `reglyco-repack`: the deterministic part of GlycoRepack's "Mode A"
  for an asparagine with GlcNAc. 720 candidate poses over χ1, χ2 and the
  glycosidic φ, sixteen terms per pose against the packed pocket, the fixed
  scorer, a diverse short list of twelve, and the final choice among relaxed
  candidates. Its constants are exported from the GlycoRepack pipeline
  (`crates/reglyco-repack/tables/PROVENANCE.md`).
- Held to the pipeline: over its two open benchmark sets (283 sites) every
  term agrees to rounding and the short list is the same at every site; the
  final choice is the same at all 157 sites of the deposited-backbone set.

### Place: the first sugar from the protein around it

- New crate `reglyco-packer`: LigandMPNN's side-chain packer in plain Rust
  (no ONNX, no machine-learning runtime; the same code natively and in the
  browser). It reproduces LigandMPNN to rounding (built atoms within 1e-5 Å).
  The 14 MB of weights are not in the repository; their SHA-256 is pinned in
  `crates/reglyco-packer/weights.json`, and the browser release carries the
  file named by `REGLYCO_PACKER_WEIGHTS` under `packer/`.
- `reglyco place --input protein.pdb --site A:123 --packer packer.safetensors`
  and `reglyco-relax::place`: the packer says where the asparagine would
  point, 720 poses are scored, five are relaxed with their neighbours in OBC2
  and one is chosen by fixed weights (GlycoRepack's "Mode A").
- A Build with `options.repack` and the asset `packer.safetensors` places the
  first sugar of every N-glycan it is about to build, writes the placed side
  chains into the protein and holds the search to the placed attachment
  angles, so that it only chooses the conformer of the rest of the glycan;
  Repair follows. `analysis.place` lists the sites, and the engine's
  capabilities report `place`. Without the asset the Build runs as before.
- Held to the pipeline on its two open sets. On the 157 sites released after
  AlphaFold 3's cut-off the port gives a first-sugar RMSD of 1.908 Å in the
  mean (pipeline 1.956, AlphaFold 3 co-fold 2.027), median 1.174 Å, 74.8%
  under 2 Å, no severe clash; on the 148 development sites 1.693 Å (pipeline
  1.521, whose weights were fitted there), median 1.177 Å, 76.4% under 2 Å.
  `docs/place.md` has the tables and the limits.
- The report judges every built N-glycan by the rule Repack reports by, a van
  der Waals overlap with the protein deeper than 0.6 Å: `searchDiagnostics`
  sites carry `severeClash`, `vdwOverlap` and `severePartners`, and a clashing
  build says so in its warnings. The search itself still works with its plain
  distance test.
- Binary assets given as a `Uint8Array` are read (they did not match
  `AssetData` before).

### GlcNAc scan

- The scan returns its model: the output structure carries a GlcNAc on every
  site that passes together (status `compatible`), in the poses that were
  tested; `analysis.scanModel.sites` lists them. A scan in which nothing
  passes still returns the input. Deposited glycans, which the scan ignores,
  are not in the model.

### Browser report

- The PDF report follows the on-page report: a headline of what was made, one
  row per site (glycan, attachment angles, placement), the Repack table when
  there is one, and the run details. It runs onto further pages for many
  sites.

## 0.2.3 - 2026-10-15

Everything since 0.2.2. The command line gains GlycoShape logins for Level 2
data and runs density fitting with GlycoFlow; it builds against GlySys 0.1.2,
crabSAXS 0.1.1 and crabWURCS 0.3.3.

### GlycoShape data

- `reglyco login`, `reglyco logout` and `reglyco whoami`: a device login
  (RFC 8628) to the GlycoShape site. `reglyco login` prints a code to enter at
  `https://glycoshape.org/device`; the login is kept for Level 2 data only in
  `credentials.json` of the configuration folder (`$REGLYCO_CONFIG_DIR`,
  `$XDG_CONFIG_HOME/reglyco`, `~/.config/reglyco`, `%APPDATA%\reglyco`),
  readable by its owner only, and sent only with Level 2 requests to the site
  that issued it. `--level 2` selects Level 2 for accounts the GlycoShape team
  has given access; a refusal says why (not logged in, no access, terms to
  accept). Level 1 needs nothing, as before.
- Ensembles are fetched from `https://glycoshape.org` (glycoshape.io is
  retired), at Level 1 by default.
- Linkage torsions follow the definitions each GlycoShape entry declares:
  entries re-analysed with the IUPAC definitions (conventions version 2) and
  older entries (version 1) are both measured on their own atoms, and a point
  is not placed in the populations of a reference with other definitions.

### Density fitting

- `refine --objective density` fits glycans into X-ray and cryo-EM maps with
  GlycoFlow (`reglyco-glycoflow`, engine `glycoflow-core`); the earlier
  density fitter and its options are removed. Fits cover N-glycans,
  O-glycans, C-mannose and the other glycosylated residues (Ser, Thr, Trp,
  Tyr, Hyp, Hyl, Cys), infer a glycan out of density, score the deposited
  glycan with the same objective, and can extend a fit past the density as an
  ensemble.
- The GlycoFlow model is not part of ReGlyco. It is used after its licence is
  accepted (`--accept-glycoflow-license`, or `GLYCOFLOW_ACCEPT_LICENSE=1` for
  one run) and is loaded from `--glycoflow-model` / `$GLYCOFLOW_MODEL`, or
  downloaded from the gated Hugging Face repository `Ojas-Singh/glycoflow`
  with the user's token, at a pinned revision with SHA-256 checks
  (`reglyco glycoflow-model`).
- `validate --site` focuses the structural checks on one site; N-acetyl bond
  lengths for PDB component names; a metal coordination bond limit.

### Fixes

- The steric test skipped the first three atoms of every glycan by count, so
  H1 and one ring atom of the first sugar were never tested. It now skips only
  the glycan atom bonded to the protein, and a side chain turned to a library
  rotamer is tested against the rest of the protein.
- Glycosidic phi rotates about the child's anomeric carbon (C2 for sialic
  acids, which used to rotate about a line through the carboxyl carbon).
- crabWURCS 0.3.3: reports show the glycans as their coordinates describe
  them and list where residue names and atoms disagree; site discovery reads
  with the names deciding, so `refine` builds what it built before and records
  each disagreement.

### Browser

- Large ensembles stay within the wasm32 heap; torsion analysis of large
  ensembles is linear; multi-model inputs are relaxed from compact frame
  storage; browser releases include the WebGPU artifacts and record their
  provenance.

### Packaging

- The published crates share the workspace version (0.2.3). `glycoflow-core`
  (0.1.1) and `reglyco-glycoflow` are published for the first time; they hold
  open-source code only, not the GlycoFlow model. `reglyco-wasm` and
  `reglyco-pdf-wasm` are built into the browser bundles and are no longer
  published to crates.io.
- Releases: `scripts/check_release.sh`, `scripts/publish_crates.sh`,
  `scripts/release_binary.sh` and a tag-triggered release workflow
  ([`docs/release.md`](docs/release.md)).
