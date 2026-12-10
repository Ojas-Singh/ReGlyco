"""The merge rules (link and geometry reverts, B-factors) on a real first-pass site, with the refinement's output made up."""
import copy
import json
import shutil
from pathlib import Path

import pytest

from reglyco_xray_refine import Settings
from reglyco_xray_refine.describe import describe
from reglyco_xray_refine.merge import merge
from reglyco_xray_refine.refine import read_rows

DATA = Path(__file__).parent / "data" / "7PZ6"
NAME = "7PZ6_A138"


def case(tmp_path):
    fit = tmp_path / "fit"
    shutil.copytree(DATA / "fit", fit)
    man = json.load(open(DATA / "manifest.json"))
    man["cif"] = str(DATA / "deposit.cif.gz")
    (tmp_path / "manifest.jsonl").write_text(json.dumps(man) + "\n")
    return fit, tmp_path / "manifest.jsonl"


def refined_files(fit, row, link=None, geometry=None, moved=0.2):
    """What `refine` + the engine's describer leave for the site: <name>.final.pdb/.report.json and a final row."""
    d = fit / "7PZ6"
    first = json.load(open(d / f"{NAME}.json"))
    (d / f"{NAME}.final.pdb").write_text((d / f"{NAME}.pdb").read_text().replace(" 30.00", " 45.00"))
    json.dump(first, open(d / f"{NAME}.final.report.json", "w"))
    new = copy.deepcopy(row)
    new["result"]["xray"] = dict(status="refined", choice="fit", cc=0.9, cc_deposit=0.9, d_cc=0.0, chemistry_changed=False, density_prefers_deposit=False)
    if link:
        new["result"]["link"].update(link)
    if geometry:
        new["result"]["comparison"]["fit"].update(geometry)
    (fit / "final.jsonl").write_text(json.dumps(new) + "\n")
    json.dump({"entry": "7PZ6", "status": "ok", "sites": {NAME: dict(status="refined", choice="fit")}}, open(d / "xray.json", "w"))


def test_refined_site_takes_the_final_model(tmp_path):
    fit, man = case(tmp_path)
    row = read_rows(fit)[NAME]
    refined_files(fit, row)
    count = merge(fit, Settings(), man)
    assert dict(count) == {"refined, fit": 1}
    assert (fit / "7PZ6" / f"{NAME}.engine.pdb").exists() and " 45.00" in (fit / "7PZ6" / f"{NAME}.pdb").read_text()
    assert json.loads((fit / "results.jsonl").read_text())["result"]["xray"]["status"] == "refined"
    assert (fit / "engine.jsonl").exists()
    assert dict(merge(fit, Settings(), man)) == {}  # merging again changes nothing


@pytest.mark.parametrize("what", ["link", "geometry"])
def test_a_spoiled_link_or_geometry_reverts_to_the_first_pass(tmp_path, what):
    fit, man = case(tmp_path)
    row = read_rows(fit)[NAME]
    if what == "link":
        refined_files(fit, row, link={"angle": 145.0})
    else:
        refined_files(fit, row, geometry={"bond_rmsd": 0.05})
    count = merge(fit, Settings(), man)
    assert list(count) == [f"not refined: {'link outside' if what == 'link' else 'geometry stretched'} after the refinement (first pass kept)"]
    out = json.loads((fit / "results.jsonl").read_text())
    assert out["result"]["xray"]["status"] == "not refined" and "first pass is the model" in out["result"]["xray"]["reason"]
    assert (fit / "7PZ6" / f"{NAME}.refined.pdb").exists()
    assert " 45.00" in (fit / "7PZ6" / f"{NAME}.refined.pdb").read_text()
    # the first pass stays the model; its default B-factors are replaced by the anchor residue's
    assert out["result"]["xray"]["b_factors"]["source"] == "anchor"
    b = out["result"]["xray"]["b_factors"]["b"]
    assert f"{b:6.2f}" in (fit / "7PZ6" / f"{NAME}.pdb").read_text()


def test_link_revert_can_be_switched_off(tmp_path):
    fit, man = case(tmp_path)
    refined_files(fit, read_rows(fit)[NAME], link={"angle": 145.0})
    assert dict(merge(fit, Settings(link_revert=False), man)) == {"refined, fit": 1}


def test_python_describer_makes_a_row_from_the_first_pass(tmp_path):
    fit, man = case(tmp_path)
    rows = read_rows(fit)
    d = fit / "7PZ6"
    first = json.load(open(d / f"{NAME}.json"))
    atoms = []
    for line in (d / f"{NAME}.pdb").read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atoms.append([line[12:16].strip(), float(line[30:38]) + 0.01, float(line[38:46]), float(line[46:54]), 41.5])
    link_atoms = {n: [float(k), 0.5 * k * k, 1.0] for k, n in enumerate(rows[NAME]["result"]["link"]["atoms"])}
    json.dump(dict(name=NAME, choice="fit", residues=[dict(path="r", ccd="NAG", atoms=atoms)], asn=None, link_atoms=link_atoms,
                   xray=dict(status="refined", choice="fit")), open(d / f"{NAME}.final.json", "w"))
    assert describe(fit, rows) == 1
    row = json.loads((fit / "final.jsonl").read_text())
    assert row["result"]["xray"]["choice"] == "fit" and row["result"]["final"]["describer"] == "python"
    assert row["result"]["comparison"]["fit"]["bond_rmsd"] < 0.01  # a 0.01 A shift of every atom in x
    assert " 41.50" in (d / f"{NAME}.final.pdb").read_text()


def test_merge_for_one_entry_leaves_the_rows_of_other_entries_alone(tmp_path):
    fit, man = case(tmp_path)
    refined_files(fit, read_rows(fit)[NAME])
    assert dict(merge(fit, Settings(), man, {"1ABC"})) == {}
    assert "xray" not in json.loads((fit / "results.jsonl").read_text())["result"]
    assert (fit / "final.jsonl").exists()  # not theirs to remove
    assert dict(merge(fit, Settings(), man, {"7PZ6"})) == {"refined, fit": 1}
