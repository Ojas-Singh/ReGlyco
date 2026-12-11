"""servalcat runs and the local density correlation of a residue."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import gemmi
import numpy as np

from .site_model import find, heavy

RADIUS = 1.5  # the density correlation of a residue: grid points within this distance of its atoms


def clean_data(sf: str, labin: str, free, work: Path) -> str:
    """The reflection file for the runs. A measured reflection without a test-set flag stops servalcat: such
    reflections are left out of a copy, as `Data` leaves them out."""
    labels = labin.split(",")
    if free is None or len(labels) < 3:
        return sf
    mtz = gemmi.read_mtz_file(sf)
    value, flag = (np.array(mtz.column_with_label(l)) for l in (labels[0], labels[2]))
    bad = np.isfinite(value) & ~np.isfinite(flag)
    if not bad.any():
        return sf
    work.mkdir(parents=True, exist_ok=True)
    mtz.set_data(np.array(mtz.array)[~bad])
    mtz.write_to_file(str(work / "data.mtz"))
    return str(work / "data.mtz")


def servalcat(work: Path, prefix: str, model: Path, sf: str, info: dict, config: Path, timeout: int, cfg):
    cmd = [cfg.servalcat, "refine_xtal_norefmac", "--hklin", sf, "--labin", info["labin"], "--model", str(model), "--monlib", cfg.monlib,
           "--adp", info["adp"], "--ncycle", str(info.get("cycles", cfg.cycles)), "-s", "xray", "--newligand_continue", "-o", prefix,
           "--no_weight_adjust", "--config", str(config)]
    if info.get("ring_restraints", True):
        cmd += ["--keywords", "restr tors include resi * name ring*"]
    if info["free_flag"] is not None:
        cmd += ["--free", str(info["free_flag"])]
    if info["limit"]:
        cmd += ["-d", str(info["limit"])]
    if info["hydrogens"]:
        cmd.append("--hout")
    if info.get("dictionaries"):
        cmd += ["--ligand", *info["dictionaries"]]
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=work, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"servalcat ran longer than {timeout} s", time.time() - t
    if r.returncode != 0 or not (work / f"{prefix}.mmcif").exists():
        return "servalcat: " + ((r.stderr or r.stdout).strip().splitlines() or ["?"])[-1][:300], time.time() - t
    return None, time.time() - t


# ---------------------------------------------------------------- the density around a residue


def local_cc(mtz_path: Path, model, wanted: dict) -> dict:
    """Per residue: the correlation of the run's 2mFo-DFc map with its model density, within RADIUS of the atoms."""
    mtz = gemmi.read_mtz_file(str(mtz_path))
    rate = 4.0
    size = mtz.get_size_for_hkl(sample_rate=rate)
    while np.prod(size) > 2.5e8 and rate > 2.5:  # very large cells: a coarser grid
        rate -= 0.5
        size = mtz.get_size_for_hkl(sample_rate=rate)
    best = mtz.transform_f_phi_to_map("FWT", "PHWT", exact_size=size)
    calc = mtz.transform_f_phi_to_map("FC", "PHFC", exact_size=size)
    mask = gemmi.Int8Grid(*size)
    mask.spacegroup = best.spacegroup
    mask.set_unit_cell(best.unit_cell)
    mask.fill(0)
    cell = best.unit_cell
    rec = cell.reciprocal()
    reach = RADIUS * np.array([rec.a, rec.b, rec.c])  # of a sphere, in fractional coordinates
    n = np.array(size)
    out = {}
    for label, key in wanted.items():
        _, res = find(model, key)
        if res is None:
            continue
        atoms = heavy(res)
        frac = np.array([cell.fractionalize(a.pos).tolist() for a in atoms])
        lo = np.floor((frac.min(0) - reach) * n).astype(int) - 1
        shape = np.minimum(np.ceil((frac.max(0) + reach) * n).astype(int) + 2 - lo, n)
        for a in atoms:
            mask.set_points_around(a.pos, radius=RADIUS, value=1)
        m = mask.get_subarray(lo.tolist(), shape.tolist()) > 0
        b, c = best.get_subarray(lo.tolist(), shape.tolist())[m], calc.get_subarray(lo.tolist(), shape.tolist())[m]
        for a in atoms:
            mask.set_points_around(a.pos, radius=RADIUS, value=0)
        cc = float(np.corrcoef(b, c)[0, 1]) if len(b) > 2 and b.std() > 0 and c.std() > 0 else None
        out[label] = dict(cc=cc, b=float(np.mean([a.b_iso for a in atoms])))
    return out
