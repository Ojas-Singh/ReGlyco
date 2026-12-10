"""End to end with servalcat on one small entry (7PZ6, 1.45 A, one NAG on Asn138) and a trimmed monomer library.

Expected numbers are those of the PDB-wide database (run v2asn): the choice and local correlations of the site, R-free of the
published, refined-deposit and final models, and the final coordinates of the glycan.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.servalcat

DATA = Path(__file__).parent / "data"


def atoms(path):
    return [(l[12:16], np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]), float(l[60:66]))
            for l in Path(path).read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    if shutil.which("servalcat") is None:
        pytest.skip("servalcat is not installed")
    w = tmp_path_factory.mktemp("case")
    case = w / "7PZ6"
    shutil.copytree(DATA / "7PZ6", case)
    man = json.load(open(case / "manifest.json"))
    man["cif"] = ""
    (case / "manifest.jsonl").write_text(json.dumps(man) + "\n")
    cmd = ["reglyco-xray-refine" if shutil.which("reglyco-xray-refine") else sys.executable, ]
    cmd = ([shutil.which("reglyco-xray-refine")] if shutil.which("reglyco-xray-refine") else [sys.executable, "-m", "reglyco_xray_refine"]) + [
        "run", "--manifest", str(case / "manifest.jsonl"), "--fit", str(case / "fit"), "--entry", "7PZ6", "--deposit", str(case / "deposit.cif.gz"),
        "--sf", str(case / "sf.cif.gz"), "--monlib", str(DATA / "monlib-mini"), "--jobs", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return case, r.stdout


def test_decision_and_r_factors_match_the_database(ran):
    case, out = ran
    want = json.load(open(case / "expected.json"))
    got = json.load(open(case / "fit" / "7PZ6" / "xray.json"))
    assert got["status"] == "ok" == want["status"]
    s, t = got["sites"]["7PZ6_A138"], want["sites"]["7PZ6_A138"]
    assert (s["status"], s["choice"], s["chemistry_changed"]) == (t["status"], t["choice"], t["chemistry_changed"])
    assert s["d_cc"] == pytest.approx(t["d_cc"], abs=2e-3) and s["cc"] == pytest.approx(t["cc"], abs=2e-3)
    for k in ("published", "deposit refined", "fit refined", "final"):
        assert got["r"][k]["r_free"] == pytest.approx(want["r"][k]["r_free"], abs=2e-4)
        assert got["r"][k]["r_work"] == pytest.approx(want["r"][k]["r_work"], abs=2e-4)
    assert "reglyco-xray-refine 1." in out


def test_final_model_matches_the_database_models(ran):
    case, _ = ran
    a, b = atoms(case / "fit" / "7PZ6" / "7PZ6_A138.pdb"), atoms(case / "DATA_EXPECTED.pdb") if False else atoms(DATA / "7PZ6" / "expected_site.pdb")
    assert [x[0] for x in a] == [x[0] for x in b]
    assert np.sqrt(np.mean([np.sum((x[1] - y[1]) ** 2) for x, y in zip(a, b)])) < 0.05
    assert max(abs(x[2] - y[2]) for x, y in zip(a, b)) < 0.5  # B-factors
    assert (case / "fit" / "7PZ6" / "7PZ6_A138.engine.pdb").exists()  # the first pass is kept
    row = json.loads(next(l for l in (case / "fit" / "results.jsonl").read_text().splitlines()))
    assert row["result"]["xray"]["status"] == "refined"
    assert json.load(open(case / "fit" / "7PZ6" / "xray-version.json"))["citation"].startswith("reglyco-xray-refine")


def test_entry_beyond_the_limit_gets_b_only_factors_and_equal_values_as_the_database(tmp_path):
    """5SVS, 4.0 A: no coordinate refinement; the glycans get the B-factors of a B-only refinement, as in round 3."""
    if shutil.which("servalcat") is None:
        pytest.skip("servalcat is not installed")
    case = tmp_path / "5SVS"
    shutil.copytree(DATA / "5SVS", case)
    man = json.load(open(case / "manifest.json"))
    man["cif"] = ""
    (case / "manifest.jsonl").write_text(json.dumps(man) + "\n")
    cmd = ([shutil.which("reglyco-xray-refine")] if shutil.which("reglyco-xray-refine") else [sys.executable, "-m", "reglyco_xray_refine"]) + [
        "run", "--manifest", str(case / "manifest.jsonl"), "--fit", str(case / "fit"), "--entry", "5SVS", "--deposit", str(case / "deposit.cif.gz"),
        "--sf", str(case / "sf.cif.gz"), "--monlib", str(DATA / "monlib-mini"), "--jobs", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    x = json.load(open(case / "fit" / "5SVS" / "xray.json"))
    assert x["status"].startswith("not refined: resolution beyond 3 A")
    want = json.load(open(case / "expected_b.json"))["ours_b"]
    rows = [json.loads(l) for l in open(case / "fit" / "results.jsonl")]
    assert {r["result"]["xray"]["b_factors"]["source"] for r in rows} == {"b-only"}
    for name, paths in want.items():
        naming = json.load(open(case / "fit" / "5SVS" / f"{name}.json"))["fit"]["naming"]
        index = {(q["chain"], q["number"]): q["path"] for q in naming}
        for line in (case / "fit" / "5SVS" / f"{name}.pdb").read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")):
                path = index[(line[21], int(line[22:26]))]
                assert float(line[60:66]) == pytest.approx(paths[path][line[12:16].strip()], abs=0.05)
