"""B-factors of glycans that no coordinate refinement gave B-factors (the round-3 rule of the PDB-wide database).

* `anchor_b`: the B of the residue a glycan is linked to, for every atom of the glycan. Used for cryo-EM models and for X-ray
  sites that were not refined. It is independent of the X-ray step: apply it to any ReGlyco Fit output
  (`reglyco-xray-refine anchor-b`).
* `set_b_atoms`: per-atom B-factors (the B-only refinement of entries beyond the resolution limit) into a site's PDB file.

A model whose atoms do not all carry the default B of 30.00 is left alone, so applying a rule twice changes nothing.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import gemmi

DEFAULT_B = "30.00"


def parse_site(text: str, rename: dict | None = None) -> tuple[str, int, str]:
    """"A:123" or "A:123B" -> (chain, number, insertion code); `rename` maps the site model's chain names to the deposit's."""
    m = re.match(r"(.+):(-?\d+)(\S?)$", text)
    if not m:
        raise ValueError(f"not a site: {text!r}")
    back = {w: o for o, w in (rename or {}).items()}
    return back.get(m.group(1), m.group(1)), int(m.group(2)), m.group(3)


def anchor_b(deposit, site: str, rename: dict | None = None) -> float | None:
    """The B of the anchor residue of a site in the first model of the deposit (path to an mmCIF/PDB file, or a gemmi
    structure): the mean `B_iso_or_equiv` over its heavy atoms of the first alternate location (the atoms without one, or
    location A), occupancy not weighted, to two decimals. None when the residue is not found."""
    st = deposit if isinstance(deposit, gemmi.Structure) else gemmi.read_structure(str(deposit))
    chain, num, icode = parse_site(site, rename)
    for ch in st[0]:
        if ch.name != chain:
            continue
        for r in ch:
            if r.seqid.num == num and r.seqid.icode.strip() == icode:
                bs = [a.b_iso for a in r if a.element.name != "H" and a.altloc in ("\0", "A")]
                if bs:
                    return round(sum(bs) / len(bs), 2)
    return None


def _atom_lines(lines: list[str]) -> list[int]:
    return [i for i, line in enumerate(lines) if line.startswith(("ATOM", "HETATM"))]


def has_default_b(text: str) -> bool:
    """Whether every atom of a PDB text (all models) has B = 30.00, the value a model carries when nothing gave it B-factors."""
    lines = text.split("\n")
    atoms = _atom_lines(lines)
    return bool(atoms) and all(lines[i][60:66].strip() == DEFAULT_B for i in atoms)


def set_b_all(text: str, b: float) -> str:
    """Every atom of the PDB text takes the B `b`."""
    lines = text.split("\n")
    for i in _atom_lines(lines):
        lines[i] = lines[i][:60] + f"{b:6.2f}" + lines[i][66:]
    return "\n".join(lines)


def set_b_atoms(text: str, naming: list[dict], values: dict) -> str | None:
    """Per-atom B-factors into a site's PDB text. `naming`: the site record's `fit.naming` (path, chain, number,
    insertion_code of each residue as written in the file); `values`: {path: {atom name: B}}, the same B in every model.
    None when an atom of the file has no value (the file is then left as it is)."""
    index = {(q["chain"], int(q["number"]), (q.get("insertion_code") or "").strip()): q["path"] for q in naming}
    lines = text.split("\n")
    for i in _atom_lines(lines):
        line = lines[i]
        path = index.get((line[21], int(line[22:26]), line[26].strip()))
        b = (values.get(path) or {}).get(line[12:16].strip())
        if b is None:
            return None
        lines[i] = line[:60] + f"{b:6.2f}" + line[66:]
    return "\n".join(lines)


def read_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    return (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode()
