#!/usr/bin/env python
"""The flanking-angle level of every linkage of many glycans, from the Python reference: ``scan_levels.json`` of the parity fixtures.

    PYTHONPATH=<GlycoFlow worktree> python export_flank_scan.py --library residue_library.json --table flank_table_train.pkl \\
        --index data/md_allatom_v7/index.json [--keys keys_new32.txt] --out flank_fixtures/scan_levels.json

For every GLYCAM name (the ``key`` of each row of ``--index``, and every line of ``--keys``) the template is built, ``flank.flank_plan``
is made and the file records, per linkage in sugar order, [level, chain atoms, training glycans] (``null`` if the name cannot be built).
``tests/tree_flank_parity.rs::levels_match_python_on_a_thousand_glycans`` compares the Rust engine against it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--keys", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--glycoflow", type=Path, default=Path("/home/ojas/GlycoFlow-runs/v11"))
    a = p.parse_args()
    sys.path.insert(0, str(a.glycoflow))
    from glycoflow.builder import ResidueLibrary
    from glycoflow.evaluate import build_templates
    from glycoflow.flank import flank_plan, load_table

    lib, table = ResidueLibrary.load(a.library), load_table(a.table)
    keys = [r["key"] for r in json.loads(a.index.read_text())]
    if a.keys:
        keys += [k for k in a.keys.read_text().split("\n") if k]
    out = {}
    for k in keys:
        try:
            plan = flank_plan(build_templates(lib, k, n_templates=1), table)
        except Exception as ex:  # noqa: BLE001 - a name the builder cannot make
            print(f"{k}: {ex!r:.100}")
            out[k] = None
            continue
        out[k] = [[L["level"], len(L["chain"]), None if L["entry"] is None else int(L["entry"]["n_glycans"])] for L in plan.links]
    a.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{a.out}: {len(out)} glycans, {sum(len(v) for v in out.values() if v)} linkages, {sum(v is None for v in out.values())} not built")


if __name__ == "__main__":
    main()
