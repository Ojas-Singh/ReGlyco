#!/usr/bin/env python
"""Export GlycoFlow's flanking-angle table (``glycoflow/resources/flank_table_train.pkl``) for the Rust engine.

    python export_flank_table.py --table flank_table_train.pkl --out /path/to/model/flank_table.json

The pickle holds, per context level (d, c, b, a, e, f), the mean flanking angles (degrees) of the glycosidic bridges of the
859 training glycans (``glycoflow/flank.py``). The engine reads the same table from ``flank_table.json`` in the model
directory (``glycoflow_core::tree::flank``); the file is written deterministically (entries sorted by key), so exporting
the same pickle again gives the same bytes.

File format, version 1 (version 2 adds, per row, the bridge-angle mean in degrees as a sixth element, and a ``support`` block with the
training glycans of every linkage type)::

    {"kind": "flank_table", "version": 1,
     "source": {"file": ..., "sha256": ..., "table_version": 1, "n_train": 859, "n_instances": 5063, "stride": 16, ...},
     "levels": ["d", "c", "b", "a", "e", "f"],      # finest first: the order of the back-off
     "counts": {"d": 1199, ...},                    # contexts per level
     "code_table": {"VA": ["DGalpNAc", "a"], ...},  # residue code (resname[1:]) -> (monosaccharide, anomer)
     "tables": {"d": [[key, n_chain, n_glycans, n_instances, [mean angles in degrees]], ...], ...}}

``key`` is the context of the linkage as text: tuples are ``(a,b,...)``, sets ``{a,b,...}`` with the members sorted as
text, booleans ``T`` / ``F`` (see ``key_text``); the engine builds the same text from the linkage it looks up. The mean
angles are, in order, x1 and x2 (the two angles at the anomeric carbon between the glycosidic oxygen and its ring
neighbours, in atom-name order), one angle per chain atom from the glycosidic oxygen down to the acceptor's ring
(``n_chain`` of them), then y1 and y2 (the same at the acceptor's first ring atom). The table's ``sign`` and standard
deviations are not exported: the engine keeps the chirality side of its template and uses the means only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

LEVELS = ["d", "c", "b", "a", "e", "f"]


def key_text(obj) -> str:
    """Canonical text of a context key (nested tuples, frozensets, strings, booleans, integers)."""
    if isinstance(obj, (frozenset, set)):
        return "{" + ",".join(sorted(key_text(v) for v in obj)) + "}"
    if isinstance(obj, tuple):
        return "(" + ",".join(key_text(v) for v in obj) + ")"
    if isinstance(obj, bool):
        return "T" if obj else "F"
    if isinstance(obj, str):
        if any(c in obj for c in "(){},"):
            raise ValueError(f"key part {obj!r} contains a separator")
        return obj
    if isinstance(obj, int):
        return str(obj)
    raise TypeError(f"cannot write {obj!r} ({type(obj).__name__}) in a context key")


def export(table_path: Path, out: Path, weights_sha256: str | None = None) -> dict:
    """Write ``flank_table.json``. Version 2 (when the pickle has the bridge-angle means of ``scripts/tree/build_flank_table.py`` of the
    v13 GlycoFlow code) adds the mean bridge angle of every context and the training support of every linkage type; version 1 otherwise.
    The same function is ``export_flank_table`` of GlycoFlow's ``scripts/tree/export_rust.py``."""
    raw = Path(table_path).read_bytes()
    t = pickle.loads(raw)
    if t["levels"] != LEVELS:
        raise ValueError(f"unexpected levels {t['levels']}")
    tables, counts, has_bridge = {}, {}, True
    for lv in LEVELS:
        rows = []
        for (key, n_chain), ent in t["table"][lv].items():
            mean = [float(v) for v in ent["mean"]]
            if len(mean) != 4 + int(n_chain):
                raise ValueError(f"level {lv}: {key_text(key)} has {len(mean)} angles for {n_chain} chain atoms")
            br = ent.get("bridge_mean")
            has_bridge = has_bridge and br is not None
            rows.append([key_text(key), int(n_chain), int(ent["n_glycans"]), int(ent["n_instances"]), mean, None if br is None else float(br)])
        rows.sort(key=lambda r: (r[0], r[1]))
        if len({(r[0], r[1]) for r in rows}) != len(rows):
            raise ValueError(f"level {lv}: two contexts have the same text")
        tables[lv], counts[lv] = rows, len(rows)
    if not has_bridge:
        for lv in LEVELS:
            for r in tables[lv]:
                r.pop()
    support = {}
    for (key, _n_chain), ent in t["table"]["a"].items():
        k = key_text(key)
        support[k] = max(support.get(k, 0), int(ent["n_glycans"]))
    src = {
        "file": Path(table_path).name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "table_version": int(t["version"]),
        "n_train": int(t["n_train"]),
        "n_instances": int(t["n_instances"]),
        "stride": int(t["stride"]),
        "splits": list(t.get("splits", ["train"])),
        "description": str(t["source"]),
        "angle_order": str(t["angle_order"]),
        "bridge_means": has_bridge,
    }
    if weights_sha256:
        src["weights_sha256"] = weights_sha256
    doc = {
        "kind": "flank_table",
        "version": 2 if has_bridge else 1,
        "source": src,
        "levels": LEVELS,
        "counts": counts,
        "code_table": {str(k): [str(v[0]), str(v[1])] for k, v in sorted(t["code_table"].items())},
        "tables": tables,
    }
    if has_bridge:
        doc["support"] = {"n_train": int(t["n_train"]), "rare_below": 5, "link_types": dict(sorted(support.items()))}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=True) + "\n")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, required=True, help="flank_table_train.pkl")
    p.add_argument("--out", type=Path, required=True, help="flank_table.json (in the model directory)")
    a = p.parse_args()
    doc = export(a.table, a.out)
    size = a.out.stat().st_size
    print(f"{a.out}: {size:,} bytes; contexts per level {doc['counts']}; {len(doc['code_table'])} residue codes; "
          f"{doc['source']['n_train']} training glycans, {doc['source']['n_instances']} linkages")


if __name__ == "__main__":
    main()
