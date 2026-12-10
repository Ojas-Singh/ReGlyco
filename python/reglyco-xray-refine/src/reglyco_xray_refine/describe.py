"""Describing the refined models, in Python: the rows `merge` reads (`final.jsonl`) and the final site files.

The PDB-wide database describes the refined coordinates with the fitting engine itself (the runner started with
PDBWIDE_FINAL=1, which scores them with the engine's prior and reads the link ideal values from its tables). Without the
engine this module makes the same rows from the first pass's row and the refinement's coordinates: the link of the root to
the anchor (bond, angle: recomputed), the covalent geometry of the glycan (`comparison.fit.bond_rmsd`, `one_three_rmsd`:
rms change of the glycan's bond lengths and 1-3 distances against the first pass, whose own distance from the engine's
ideal values is 0.002 A), and the refinement record. Everything else in the row (log-likelihoods, objective, density
fractions) stays the first pass's; `result.final.describer` says which describer made the row.
"""
from __future__ import annotations

import copy
import itertools
import json
import os
from pathlib import Path

import numpy as np

DESCRIBER = "python"


def _angle(a, b, c) -> float:
    u, v = np.subtract(a, b), np.subtract(c, b)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def _graph(xyz: dict, cutoff: float = 1.85):
    """Bonds (pairs closer than `cutoff`, heavy atoms) and 1-3 pairs of a set of atoms {key: position}."""
    keys = list(xyz)
    p = np.array([xyz[k] for k in keys])
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    bonds = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys)) if d[i, j] < cutoff]
    nb = {i: set() for i in range(len(keys))}
    for i, j in bonds:
        nb[i].add(j)
        nb[j].add(i)
    pairs = {tuple(sorted((a, c))) for b in nb for a, c in itertools.combinations(nb[b], 2)} - set(bonds)
    return keys, bonds, sorted(pairs)


def geometry_change(first: dict, final: dict) -> tuple[float | None, float | None]:
    """(bond rmsd, 1-3 rmsd) of the final positions against the first pass's lengths over the first pass's graph."""
    keys, bonds, pairs = _graph(first)
    a, b = np.array([first[k] for k in keys]), np.array([final[k] for k in keys])

    def rms(prs):
        if not prs:
            return None
        i, j = np.array(prs).T
        return float(np.sqrt(np.mean((np.linalg.norm(b[i] - b[j], axis=1) - np.linalg.norm(a[i] - a[j], axis=1)) ** 2)))

    return rms(bonds), rms(pairs)


def _pdb_with(text: str, coords: dict, naming: list[dict]) -> str:
    """The first model of a site PDB with new coordinates and B-factors; coords: {(path, atom name): (x, y, z, b)}."""
    index = {(q["chain"], int(q["number"]), (q.get("insertion_code") or "").strip()): q["path"] for q in naming}
    out = []
    for line in text.split("\n"):
        if line.startswith("ENDMDL"):
            out.append(line)
            break
        if line.startswith(("ATOM", "HETATM")):
            key = (index.get((line[21], int(line[22:26]), line[26].strip())), line[12:16].strip())
            x, y, z, b = coords[key]
            line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:60] + f"{b:6.2f}" + line[66:]
        out.append(line)
    return "\n".join(out) + ("\n" if not out[-1] == "" else "")


def describe_site(fit: Path, row: dict) -> dict | None:
    """Writes <name>.final.pdb and <name>.final.report.json for a site with a <name>.final.json and returns its final row."""
    name, d = row["name"], fit / row["entry"]
    fj = d / f"{name}.final.json"
    if not fj.exists():
        return None
    f = json.load(open(fj))
    first_json = json.load(open(d / f"{name}.json"))
    first_pdb = (d / f"{name}.pdb").read_text()
    coords = {(r["path"], a[0]): tuple(a[1:5]) for r in f["residues"] for a in r["atoms"]}
    new = copy.deepcopy(row)
    res = new["result"]
    old = {}
    index = {(q["chain"], int(q["number"]), (q.get("insertion_code") or "").strip()): q["path"] for q in first_json["fit"]["naming"]}
    for line in first_pdb.split("\n"):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            old[(index[(line[21], int(line[22:26]), line[26].strip())], line[12:16].strip())] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    final = {k: coords[k][:3] for k in old}
    # the link of the root to the anchor
    link = res.get("link")
    if isinstance(link, dict) and link.get("bond") is not None and link.get("angle") is not None and f.get("link_atoms"):
        atoms, c1 = link["atoms"], coords.get(("r", link.get("anomeric", "C1")))
        la = f["link_atoms"]
        if c1 is not None and all(n in la for n in atoms):
            link["bond"] = float(np.linalg.norm(np.subtract(la[atoms[-1]], c1[:3])))
            link["angle"] = _angle(la[atoms[-2]], la[atoms[-1]], c1[:3])
    bond, one_three = geometry_change(old, final)
    fit_cmp = res.setdefault("comparison", {}).setdefault("fit", {})
    fit_cmp["bond_rmsd"], fit_cmp["one_three_rmsd"] = bond, one_three
    res["xray"] = f["xray"]
    res["final"] = dict(describer=DESCRIBER, choice=f["choice"], note="link and geometry recomputed from the refined coordinates; scores of the first pass")
    text = _pdb_with(first_pdb, coords, first_json["fit"]["naming"])
    (d / f"{name}.final.pdb").write_text(text)
    report = copy.deepcopy(first_json)
    if isinstance(report.get("summary"), dict):
        report["summary"]["xray"] = f["xray"]
    json.dump(report, open(d / f"{name}.final.report.json", "w"))
    return new


def describe(fit: Path, rows: dict, entries=None) -> int:
    """Final rows of every site with a refinement result (of these entries), in <fit>/final.<entry>.jsonl, or final.jsonl
    for all; returns their number."""
    entries = sorted(entries or ())
    sel = [r for r in rows.values() if r.get("status") == "ok" and (not entries or r["entry"] in entries)]
    n = 0
    for e in entries or [None]:
        out = [r for r in (describe_site(fit, row) for row in sel if e is None or row["entry"] == e) if r]
        name = f"final.{e}.jsonl" if e else "final.jsonl"
        with open(fit / (name + ".part"), "w") as fh:
            for r in out:
                fh.write(json.dumps(r) + "\n")
        os.replace(fit / (name + ".part"), fit / name)
        n += len(out)
    return n
