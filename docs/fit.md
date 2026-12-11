# ReGlyco Fit

ReGlyco Fit fits the glycan at a glycosylation site of a deposited model into its density map, starting from the glycan
the depositor built. One library function, `reglyco_glycoflow::fit::fit_site`, does it; the website's ReGlyco Fit (WebAssembly),
the batch runner that built the PDB-wide glycoprotein database (`examples/pdbwide2.rs`) and any script call that function.

Version: **recipe `fit-r2`** (`fit::RECIPE_VERSION`, written to every record as `recipe_version`), with the crate version
(`fit::version()`: `reglyco-glycoflow <x.y.z>, recipe fit-r2`). The recipe is what `FitOptions::default()` does. A change of
what the default options do gets a new recipe string.

Cite as: *Glycans were fitted with ReGlyco Fit (reglyco-glycoflow x.y.z, recipe fit-r2); X-ray entries were then refined
with reglyco-xray-refine 1.0.0 (recipe xray-v2.2+asn-link+b; servalcat 0.4.142, CCP4 monomer library 0af022bf).* Cryo-EM
entries have no second step.

## What it does

The site keeps the glycan its depositor built. The recipe corrects it, refits it from its own coordinates, lets the map say
which of its residues it holds, and adds residues only where the map supports them.

1. **The deposited tree, corrected.** The core linkages of an N-glycan are moved to the position every N-glycan has them and
   the anomers are corrected; a glycan the source organism made itself (archaea, bacteria, giant viruses) is fitted as deposited.
2. **A fit that also starts at the deposited atoms.** The deposit joins the search as a start, so the model is never worse than
   the deposit with ideal geometry by the objective; it leaves the deposited pose only for a pose that explains the map at least
   as well. Residues whose anomer or linkage was corrected, and residues with a distorted ring or a cis N-acetyl group, take
   only their place from the deposit. Away from asparagine, a residue whose label the deposit's own geometry contradicts is
   tested against the other anomer in the map (resolution 3.0 A X-ray, 3.5 A cryo-EM, at most four residues), and a pose the
   map likes less than the deposit's gives way to the best basin from the deposit.
3. **The asparagine side chain.** At an N-linked site the amide CB-CG-ND2-C1 is trans. Where the fit cannot make it trans on
   the deposited side chain (7% of N sites are deposited with a cis amide), side chains are rebuilt under the glycan and the glycan is refitted
   on each with the link held (ND2-C1 and CG-ND2-C1 as restraints). A rebuild is taken when the amide is trans, the side chain
   is in density, the glycan stays where the map holds it, the link is within 1.30-1.65 A and 108-138 deg, no ring leaves its
   chair (20 deg), the root is bonded from the face its label says, and it is never worse in the map than the fit on the
   deposited side chain (2 log-likelihood units, no residue in density loses more than a fifth of its density). Where the map
   does not decide, the rebuild that the supported residues do not pay for is taken on the chemistry's account. Otherwise the deposited
   side chain stays and the cis amide is flagged.
4. **Residues without density.** Deposited residues the map does not hold (none from them outwards is in density) are placed by
   GlycoFlow on the residues that are, when that conformation is clearly the more usual one and the residues in density keep their
   density.
5. **Growth.** While the map supports the outermost residues, the next residues of the glycans of the expression system (the host
   class sets them) are fitted on top of the model; those that pass the support test and the density gate are added, unless a
   residue the map supported loses its support to them, or a residue in density loses more than a fifth of its density. Other anchors
   (O-, C- and S-linked) are not grown.
6. **The link.** A link outside its range (the bond and angle at the link atom) is refined once more with the link held and taken when it
   is then within; at an N-linked site this also starts from the deposit where the deposit's own link is valid (the deposit itself,
   with its covalent geometry repaired in place), and takes the candidate the map likes best that brings no ring or N-acetyl error
   and keeps the root's face. Cryo-EM models are refined a last time with the map weighted up to 32 times.
7. **The deposit floor** (anchors other than Asn). When the selected model scores below the deposit on the same map, the deposited
   coordinates are the model, unless the model mends the deposit's chemistry within a tolerance of 2 objective units.

Every deposited residue stays in the model with its verdict: **supported** (it passes the support test and the density gate),
**weak** (one of the two) or **unsupported** (neither). Added residues are in the model only when supported.

### The named second step (X-ray)

Refining a glycan against the diffraction data (servalcat; R-free, local correlation, the link held at esd 0.5 deg) needs
the reflections and a refinement program and does not run in a browser. It is a second, versioned step, the package
`reglyco-xray-refine` (`python/reglyco-xray-refine`, `docs/xray-refine.md`), which reads the files the runner writes and
writes `<name>.final.json` for each site. That sidecar goes back into the same function as a `FinalModel`
(`FinalModel::new(sidecar, report, first_result, first_pdb)`, `FitInput::final_model`), which scores the refined coordinates
with the same records (no search) and keeps the first pass's decisions; the batch runner does it with `PDBWIDE_FINAL=1`.
B-factors come from this step, not from the fit. Checked on real sidecars of the step (four sites of three entries, 1.9-2.5 A):
the library scores them identically to the runner that built the database.

### A chosen glycan, and extension

`FitInput::sequence` fits another glycan than the deposited one at a site that has one: the deposited residues that match the chosen
tree are the start, the rest is fitted from the prior and the residues are marked `chosen`; the deposit's corrections, growth and
deposit floor do not apply to it. `FitInput::extend_to` grows the glycan to a target by the growth rules above (the target replaces
the glycans of the expression system, at any anchor), so the model holds what the map supports and `SiteResult::extend` holds the
whole target with an ensemble of the rest (`FitOptions::members`).

`fit::find_sites` and `fit::find_deposited_glycan` read the deposited glycans of a model as the recipe does (a stretched link up to
2.7 A, a second glycan at the link atom), for a site finder that must not miss them.

## Using it

```rust
use reglyco_glycoflow::fit::{FitInput, FitOptions, Method, fit_site, parse_site};

let mut input = FitInput::new(&structure, Some(&pdb_text), &map, &model,
                              parse_site("A:297")?, "6CHF_A297", Method::CryoEm);
input.host_class = Some("mammalian");
let result = fit_site(&input, &FitOptions::default())?;       // the database's recipe
let browser = fit_site(&input, &FitOptions::browser())?;      // the same recipe at browser size
result.verdicts.residues            // supported / weak / unsupported, origin, density
result.model_pdb                    // the fitted glycan
```

`FitOptions` is serde-readable with defaults for every field. `SiteResult` has the summary record the database stores
(`summary`), the report (`report`), the typed `verdicts`, the glycan as PDB (`model_pdb`), optionally the protein with the
glycan (`emit_structure`), and the final `SiteFit` for analysis. Nothing reads or writes a file; the caller prepares the
model and the map.

Rules written for the next round of the database (`FitOptions::round3`: keep the deposited pose where the deposit is clean,
growth veto) are options that are off by default.

## Differences from the database that remain

The map of an X-ray entry in the database is a glycan-omit 2mFo-DFc map from servalcat; the browser uses the map it is given.
The `fast-safe` preset of the browser profile is cheaper than the `standard` preset of the database and made the same
decisions at nearly every site tested. The inputs of the database come from its preparation (`prepare.py` of GlycoFlow).

## Batch runner

`cargo run --release -p reglyco-glycoflow --features cuda --example pdbwide2 -- <model dir> <manifest.jsonl> <out dir> <cpu|cuda> [seed] [members] [shard]`
runs the function over a manifest and writes `results.jsonl`, `<entry>/<name>.json` and `<entry>/<name>.pdb`. Its
`PDBWIDE_*` environment variables map one to one to `FitOptions` (listed in the example's header). The parity tests in
`crates/reglyco-glycoflow/tests/fit_parity.rs` check that it reproduces the records of the runner that built the database.
