"""Tests that need neither servalcat nor the monomer library."""
import json
from pathlib import Path

import gemmi
import numpy as np
import pytest

from reglyco_xray_refine import Settings, bfactors, citation
from reglyco_xray_refine.cli import main
from reglyco_xray_refine.describe import _angle, geometry_change
from reglyco_xray_refine.merge import geometry_off, set_site_b
from reglyco_xray_refine.refine import adp_mode
from reglyco_xray_refine.site_model import _chair_theta, link_outside

DATA = Path(__file__).parent / "data"


def test_citation_names_the_pins():
    c = citation()
    assert "reglyco-xray-refine 1." in c and "servalcat 0.4.142" in c and "0af022bf" in c


def test_adp_mode_keeps_anisou_until_the_limit():
    cfg = Settings()
    assert adp_mode(0.0, 1.0, cfg) == "iso"
    assert adp_mode(0.9, 2.0, cfg) == "aniso"
    assert adp_mode(0.9, 2.6, cfg) == "fix"  # TLS-derived ADPs beyond 2.5 A stay as deposited


def test_link_outside_uses_the_rows_range():
    link = {"bond": 1.45, "angle": 121.0, "anchor": "ASN", "range": {"bond": [1.3, 1.65], "angle": [108.0, 138.0]}}
    assert link_outside(link) is False
    assert link_outside({**link, "angle": 142.0}) is True
    assert link_outside({"bond": None, "angle": None}) is None


def test_geometry_off_thresholds():
    cfg = Settings()
    row = lambda b, t: {"comparison": {"fit": {"bond_rmsd": b, "one_three_rmsd": t}}}
    assert geometry_off(row(0.002, 0.008), cfg) is False
    assert geometry_off(row(0.04, 0.008), cfg) is True
    assert geometry_off(row(0.002, 0.12), cfg) is True
    assert geometry_off({}, cfg) is None


def test_chair_theta_of_an_ideal_chair():
    # cyclohexane-like chair: alternating +-0.25 A about the mean plane
    ring = [(np.cos(a) * 1.45, np.sin(a) * 1.45, 0.25 * (-1) ** i) for i, a in enumerate(np.arange(6) * np.pi / 3)]
    t = _chair_theta(ring)
    assert min(abs(t), abs(t - 180)) < 1.0


def test_geometry_change_is_zero_for_the_same_atoms_and_grows_when_a_bond_stretches():
    atoms = {("r", "C1"): (0, 0, 0), ("r", "C2"): (1.5, 0, 0), ("r", "C3"): (2.2, 1.3, 0), ("r", "C4"): (3.7, 1.3, 0)}
    assert geometry_change(atoms, atoms) == (0.0, 0.0)
    stretched = {**atoms, ("r", "C4"): (3.7, 1.3, 0), ("r", "C3"): (2.2, 1.3, 0), ("r", "C2"): (1.8, 0, 0)}
    bond, one_three = geometry_change(atoms, stretched)
    assert bond > 0.1 and one_three > 0
    assert abs(_angle((1, 0, 0), (0, 0, 0), (0, 1, 0)) - 90) < 1e-9


def _structure():
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    m = gemmi.Model("1")
    ch = gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "ASN", gemmi.SeqId(61, " ")
    for n, e, b, alt in (("N", "N", 20.0, "\0"), ("CA", "C", 22.0, "\0"), ("CB", "C", 24.0, "A"), ("CB", "C", 99.0, "B"), ("ND2", "N", 30.0, "\0")):
        a = gemmi.Atom()
        a.name, a.element, a.b_iso, a.altloc = n, gemmi.Element(e), b, alt
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    return st


def test_anchor_b_is_the_mean_over_heavy_atoms_of_the_first_conformer():
    st = _structure()
    assert bfactors.anchor_b(st, "A:61") == round((20 + 22 + 24 + 30) / 4, 2)
    assert bfactors.anchor_b(st, "A:62") is None
    assert bfactors.parse_site("SA:12B", {"A": "SA"}) == ("A", 12, "B")


PDB = """MODEL        1
HETATM    1  C1  NAG A 800      -2.309  42.303  45.400  1.00 30.00           C
HETATM    2  O5  NAG A 800      -3.517  42.042  46.157  1.00 30.00           O
ENDMDL
END
"""


def test_set_b_all_and_the_default_guard():
    assert bfactors.has_default_b(PDB)
    out = bfactors.set_b_all(PDB, 55.5)
    assert " 55.50" in out and not bfactors.has_default_b(out)
    assert out.splitlines()[1][30:54] == PDB.splitlines()[1][30:54]


def test_set_b_atoms_by_path_and_atom_name():
    naming = [{"path": "r", "chain": "A", "number": 800, "insertion_code": None}]
    out = bfactors.set_b_atoms(PDB, naming, {"r": {"C1": 41.0, "O5": 42.5}})
    assert out.splitlines()[1][60:66] == " 41.00" and out.splitlines()[2][60:66] == " 42.50"
    assert bfactors.set_b_atoms(PDB, naming, {"r": {"C1": 41.0}}) is None  # an atom without a value: the file stays


def test_set_site_b_prefers_b_only_then_anchor_and_leaves_other_models_alone(tmp_path):
    d = tmp_path
    (d / "s.pdb").write_text(PDB)
    (d / "s.json").write_text(json.dumps({"fit": {"naming": [{"path": "r", "chain": "A", "number": 800, "insertion_code": None}]}}))
    st = _structure()
    dep = tmp_path / "dep.cif"
    st.make_mmcif_document().write_file(str(dep))
    cfg = Settings()
    assert set_site_b(d, "s", {"s": (str(dep), "A:61", None)}, cfg) == {"source": "anchor", "b": 24.0}
    assert set_site_b(d, "s", {"s": (str(dep), "A:61", None)}, cfg) is None  # B-factors are there now
    (d / "s.pdb").write_text(PDB)
    (d / "s.b.json").write_text(json.dumps({"source": "b-only", "atoms": {"r": {"C1": 77.0, "O5": 78.0}}}))
    assert set_site_b(d, "s", {}, cfg) == {"source": "b-only"}
    assert (d / "s.pdb").read_text().splitlines()[1][60:66] == " 77.00"


def test_cli_anchor_b_and_version(tmp_path, capsys):
    dep = tmp_path / "dep.cif"
    _structure().make_mmcif_document().write_file(str(dep))
    pdb = tmp_path / "site.pdb"
    pdb.write_text(PDB)
    main(["anchor-b", "--deposit", str(dep), "--site", "A:61", str(pdb)])
    assert "B = 24.00" in capsys.readouterr().out and " 24.00" in pdb.read_text()
    main(["anchor-b", "--deposit", str(dep), "--site", "A:61", str(pdb)])
    assert "left alone" in capsys.readouterr().out
    main(["version"])
    assert "recipe" in capsys.readouterr().out
