"""Parity with the PDB-wide database: replays archived sites (needs the extracted chunk archives; skipped otherwise).

    REGLYCO_PARITY_ARCHIVE=<root with run/chunk/{manifest.jsonl,fit/}> REGLYCO_MONLIB=<monomers> pytest -m parity
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.parity

ARCHIVE = os.environ.get("REGLYCO_PARITY_ARCHIVE")


@pytest.mark.skipif(not ARCHIVE or not os.environ.get("REGLYCO_MONLIB"), reason="REGLYCO_PARITY_ARCHIVE and REGLYCO_MONLIB not set")
def test_archived_sites_are_reproduced(tmp_path):
    here = Path(__file__).parent
    r = subprocess.run([sys.executable, str(here / "parity.py"), "run", "--archive", ARCHIVE, "--sites", str(here / "parity_sites.json"),
                        "--work", str(tmp_path), "--monlib", os.environ["REGLYCO_MONLIB"]], capture_output=True, text=True)
    print(r.stdout[-3000:])
    assert r.returncode == 0, r.stdout[-3000:]
