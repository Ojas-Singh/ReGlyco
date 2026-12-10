# reglyco-xray-refine

The X-ray step after ReGlyco Fit: the fitted glycans of an X-ray entry refined against the deposited structure factors
with servalcat (glycans only, ring restraints, link restraints), a per-site choice between the fit and the refined
deposit, B-factors for glycans of entries beyond the resolution limit, and the anchor-residue B-factor rule for models
without B-factors (cryo-EM too). Documentation: [`docs/xray-refine.md`](../../docs/xray-refine.md).

    uv pip install ./python/reglyco-xray-refine
    reglyco-xray-refine run --manifest manifest.jsonl --fit fit/ --entry 7PZ6 --deposit 7PZ6.cif.gz --sf 7PZ6-sf.cif.gz --monlib monomers/
    reglyco-xray-refine version          # the line to cite

Pinned: servalcat 0.4.142, CCP4 monomer library git 0af022bf. Tests: `python -m pytest`.
