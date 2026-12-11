# X-ray refinement of ReGlyco Fit glycans (`reglyco-xray-refine`)

ReGlyco Fit places a glycan in a map. For an X-ray entry the map is a glycan-omit 2mFo-DFc map, made with the
deposited structure factors, at the resolution of the data. A refinement program that sees the structure factors
themselves does better than a real-space fit: bond lengths, B-factors and the R-free of the entry follow the data.
`reglyco-xray-refine` is that second step. It cannot run in a browser (it runs servalcat), so it is a named,
versioned step that comes after ReGlyco Fit:

> ReGlyco Fit *vX*; X-ray entries then refined against the deposited structure factors with
> `reglyco-xray-refine 1.0.0` (recipe `xray-v2.2+asn-link+b`; servalcat 0.4.142, CCP4 monomer library
> `0af022bf`).

`reglyco-xray-refine version` prints that line; `<fit>/<ENTRY>/xray-version.json` repeats it, with every setting, next to
the results of a run. The PDB-wide database of ReGlyco Fit refits was made with this step, run as part of the
database pipeline (`scripts/pdbwide/xray_stage.py` of GlycoFlow, which this package replaces).

Code: `python/reglyco-xray-refine` (Python, AGPL-3.0-or-later like the rest of ReGlyco). It needs no model weights.

## When to use it

* Your entry is X-ray and you have its structure factors (the PDB's `<ID>-sf.cif.gz`, or an MTZ file with
  amplitudes or intensities; a free-R flag column is used when present).
* You fitted glycans with ReGlyco Fit (CLI, the PDB-wide recipe) and want the glycans' coordinates and B-factors to
  agree with the diffraction data, with the rest of the entry as deposited.
* Not for cryo-EM. For cryo-EM models only the B-factor rule is of use (`anchor-b`, below).

## What it does

For every X-ray entry, from the deposit and the fit of its sites:

1. **Two models**, which go through the same servalcat run against the deposited data: the *deposit* as published,
   and the *fit*, the deposit with the glycans of the fitted sites rebuilt (corrected residues renamed, added
   residues appended, residues the fit left out removed, the glycosidic links written again from the tree). In the run
   only the glycans of the sites move. Residues with a supported or weak verdict get coordinates and B-factors,
   residues without density keep the place GlycoFlow gave them and only their B-factors are refined. Ring torsions
   of the sugars are restrained to the monomer library's chairs with an esd of 1 degree (the library has 3; at
   2.5 to 3 A the data weight lets one ring in fourteen leave the chair otherwise), the angle CG-ND2-C1 of the
   link `pyr-ASN` has an esd of 0.5 degrees (library: 1.5), the data weight is fixed, 20 cycles. Anisotropic ADPs of
   the deposit are kept (coordinates only beyond 2.5 A, where they come from TLS groups).
2. **A decision per site**, from each run's own 2mFo-DFc map: the mean local density correlation (1.5 A around the
   residues' atoms) of the fit's residues against the deposit's. The fit is kept unless the deposit's is higher by
   more than 0.01, and the deposit is kept only if the fit changed nothing in the chemistry (identity of residues,
   anomers, links, and a cis N-acetyl, distorted ring or cis link of the deposit that the fit mended). Otherwise
   the fit stays and the record says so (`density_prefers_deposit`).
3. **R-work and R-free** (the deposit's own test set, which neither the omit map nor this refinement sees) of the
   published model, the refined deposit, the refined fit and the final model, in `xray.json`.
4. **Reverts.** After the final models are described (link to the protein, covalent geometry) a site whose refined
   model has its link outside the checked range (Asn: ND2-C1 1.30-1.65 A, CG-ND2-C1 108-138 deg) or its bonds or
   1-3 distances stretched (bond rmsd > 0.03 A or 1-3 rmsd > 0.10 A) while its first pass had them in range keeps
   the first pass; the refined model is kept beside it as `<name>.refined.pdb`.
5. **Entries beyond 3.0 A** are not refined (the refinement gains nothing on the test set there: R-free is
   lowered up to 2.8 A and changed by noise at 3.7 A). Their glycans get **B-factors only** from a B-only
   refinement: servalcat with every coordinate fixed, the glycans' B-factors free, 10 cycles, starting from B = 30.
6. **Anchor B-factors.** A glycan whose atoms all still carry the default B of 30.00 (no refinement gave it B-factors:
   sites that were not refined for another reason, e.g. alternate locations in the deposit, and sites of an entry whose
   B-only run failed) takes the mean B of the heavy atoms of the residue it is linked to in the deposit. The same rule
   serves cryo-EM models; see `anchor-b`.

Sites the step does not refine keep the fit, with the reason in `result.xray.reason`: alternate locations in the
deposit, no link to the protein defined for the anchor residue (Hyp, Hyl), more than one model, two sites sharing a
residue, no structure factors, servalcat failing. The sites of one entry go through one run.

## Install

One environment per machine, x86_64 or aarch64 (servalcat and gemmi publish wheels for both; the PDB-wide run used
both):

    uv venv --managed-python --python 3.12 ~/envs/xray
    source ~/envs/xray/bin/activate
    uv pip install ./python/reglyco-xray-refine            # servalcat==0.4.142 and gemmi come with it
    git clone https://github.com/MonomerLibrary/monomers && git -C monomers checkout 0af022bf6f7c401d59c7bf106e6709fc5f57c3d4
    export REGLYCO_MONLIB=$PWD/monomers                      # or --monlib on every command

The pins matter: servalcat's refinement is deterministic for given inputs and these versions, and a different
monomer library or servalcat changes restraints and so the numbers. Other versions run with a warning.

## Run it on your own data

Inputs are what ReGlyco Fit wrote for the entry, a manifest line and the entry's files:

    <fit>/results*.jsonl                one row per site: name, entry, method, status, site, result{...}
    <fit>/<ENTRY>/<name>.json           the site report (fit.naming, fit.deposited_residues)
    <fit>/<ENTRY>/<name>.pdb            the fitted glycan, as the site model
    manifest.jsonl                      one line per entry (below)

    {"entry": "7PZ6", "method": "X-ray", "resolution": 1.45, "cif": "7PZ6.cif.gz",
     "sites": [{"name": "7PZ6_A138", "site": "A:138", "residue": "ASN", "status": "ok", "rename": {"A": "A"}}]}

`cif` (the deposit) and the structure factors (`--sf`) can be given on the command line instead. `rename` maps the
deposit's chain names to those of the site model (identity when absent). The rows' `result` fields the step reads:
`residues[].{path, verdict}`, `asn.{rebuilt, atoms}`, `corrections`, `relinked`, `added`, `deposit_errors`,
`fit_errors`, `link.{atoms, anomeric, bond, angle, range}`.

    reglyco-xray-refine run --manifest manifest.jsonl --fit fit/ --entry 7PZ6 \
        --deposit 7PZ6.cif.gz --sf 7PZ6-sf.cif.gz --monlib $REGLYCO_MONLIB

`run` is `refine`, `describe` and `merge`; they can be run separately (`reglyco-xray-refine --help`). `describe` makes
the rows of the final models. By default it is built in: the link of the root to the anchor and the glycan's covalent
geometry are recomputed from the refined coordinates (the geometry as change against the first pass, whose own
distance from the engine's ideal values is 0.002 A); log-likelihoods and density fractions stay the first pass's.
To score the final models with the fitting engine as the database did, give its describer: the batch runner
`pdbwide2` (ReGlyco `examples/pdbwide2.rs`) reads `<name>.final.json` and writes `final*.jsonl`, `<name>.final.pdb`
and `<name>.final.report.json` when started with `PDBWIDE_FINAL=1`:

    --describe-cmd 'pdbwide2 <model dir> {manifest} {fit} cuda 0 0 0/1'

### Output (in `<fit>`)

| file | content |
|---|---|
| `<ENTRY>/<name>.pdb`, `.json` | the final model of the site and its report; the first pass is kept as `<name>.engine.pdb/.json`, a refined model that was reverted as `<name>.refined.pdb/.json` |
| `results*.jsonl` | the rows; `result.xray` holds the record below; first-pass rows are copied to `engine.jsonl` |
| `<ENTRY>/xray.json` | the entry: status, resolution, R-work/R-free of the four models, seconds, per-site record, servalcat settings (`refinement`) |
| `<ENTRY>/refined.cif.gz` | the whole refined entry (all sites, final choice per site) |
| `<ENTRY>/<name>.b.json` | beyond 3 A: the per-atom B-factors of the B-only refinement |
| `<ENTRY>/xray-version.json` | the citation line and all settings |

`result.xray` of a site: `status` (`refined` or `not refined`), `choice` (`fit` or `deposit`), `d_cc` (fit minus deposit
local correlation), `cc`, `cc_deposit`, `density_prefers_deposit`, `chemistry_changed`, `residues[]` (moved A, B, per-residue
correlations), `entry` (R-work/R-free of published, deposit_refined, fit, fit_refined, final models, test-set flag, ADP mode),
or for a site that was not refined `reason`, with `b_factors` (`{"source": "b-only"}` or `{"source": "anchor", "b": ...}`) when
B-factors were set, and for a revert `link_refined` / `geometry_refined` and what the refinement had chosen.

## B-factors without the X-ray step (cryo-EM)

    reglyco-xray-refine anchor-b --deposit 8ABC.cif.gz --site A:123 site.pdb [more.pdb] [--out new.pdb]

Every atom of the glycan takes the mean B of the heavy atoms (first alternate location, occupancy not weighted) of the
anchor residue in the deposit, to two decimals. A model that has other B-factors is left alone. In Python:
`reglyco_xray_refine.bfactors.anchor_b(deposit, "A:123")`. The rule is what the database applies to every cryo-EM
site: a map-fitted glycan has no B-factors of its own, and the anchor's is the best estimate of its neighbourhood.

## Checks

* Unit and integration tests (CI): `python -m pytest python/reglyco-xray-refine/tests`. The servalcat test refines
  7PZ6 (1.45 A) and checks decision, local correlation, R-work/R-free (1e-4) and coordinates against what the database
  holds for it, with a trimmed monomer library.
* Parity with the database (`tests/parity.py`, needs the archived chunks of the runs; `REGLYCO_PARITY_ARCHIVE=<dir> pytest -m parity`):
  26 X-ray entries, 28 sites between 1.2 and 2.9 A, taken from the run `v2asn2` (the stage with the Asn-link esd and the
  reverts). Starting from each site's archived first pass, the step reproduces the archive exactly: the same decision at
  every site (22 fit kept, 2 refined deposit kept, 4 reverted for stretched covalent geometry), the same local
  correlations, R-work and R-free of all four models (88 values, difference 0), the same coordinates and B-factors of the 24
  refined sites (difference 0 at the three decimals of a PDB file). The run `v2asn` is not comparable (it ran before the
  link esd of round 2). `tests/parity_b.py`: the anchor rule gives the database's value at 400 of 400 random sites; the
  B-only refinement agrees with round 3's to 0.01 A^2 at 8 of 9 entries beyond 3 A (one of them, 7QTV, once the model the database
  published is used in place of the first pass of the run `v2`); the ninth, 7OLY, was refitted in round 3 and its poses differ.

## Limits

* One model per deposit, no alternate locations at the sites, anchors with a defined link (Asn, Ser, Thr, Trp, Tyr,
  Cys).
* The decision rule and the reverts use the data of one entry; they say nothing on glycans of other copies.
* servalcat's `--hout` regenerates every hydrogen of a deposit that has them, which alone moves R-free slightly; the
  published R-free is computed with the same R-factor routine for all four models.
* Running time: about 20 s of CPU per refined site (two servalcat runs of two threads in parallel per entry), plus
  the B-only run (about 25 s per entry) beyond 3 A.
