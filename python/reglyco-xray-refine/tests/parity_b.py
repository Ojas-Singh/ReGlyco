"""Parity of the B-factor rules with round 3 of the database.

    python tests/parity_b.py anchor --n 400                  # the anchor rule against r3/anchor_b.json
    python tests/parity_b.py bonly --archive <root> --work <dir> --n 9   # the B-only refinement against r3/bonly_merged
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from reglyco_xray_refine import Settings, bfactors, sfdata
from reglyco_xray_refine.merge import merge
from reglyco_xray_refine.pipeline import describe, refine

R3 = Path(os.path.expanduser("~/reglyco-data/pdbwide/r3"))
MIRROR = Path(os.path.expanduser("~/reglyco-data/pdbwide/mmcif"))
SF = Path(os.path.expanduser("~/reglyco-data/pdbwide/validation/xray3/sf"))


def anchor(a):
    ref = json.load(open(R3 / "anchor_b.json"))
    names = sorted(ref)
    rng = np.random.default_rng(1)
    pick = [names[i] for i in rng.permutation(len(names))[: a.n]]
    store = Path(os.path.expanduser("~/reglyco-data/pdbwide/landscape/store/glycoproteins/v2/entries"))
    n_ok = bad = 0
    for name in pick:
        eid = name.split("_")[0]
        rec = json.load(open(store / f"{eid}.json"))
        site = next(s["site"] for s in rec["sites"] if s.get("name") == name)
        cif = next(iter(MIRROR.glob(f"*/{eid}.cif.gz")), None) or next(iter((MIRROR.parent / "mmcif_extra").glob(f"**/{eid}.cif.gz")), None)
        b = bfactors.anchor_b(cif, site)
        if b is not None and abs(b - ref[name]) < 0.006:
            n_ok += 1
        else:
            bad += 1
            print("differs", name, site, b, ref[name])
    print(f"anchor B: {n_ok}/{len(pick)} sites equal to the database's value (+-0.005), {bad} differ")


def bonly(a):
    root = Path(a.archive)
    cfg = Settings()
    cfg.monlib = a.monlib
    rng = np.random.default_rng(2)
    cand = {"3-3.5": [], "3.5-4": [], "4+": []}
    for xj in sorted(root.glob("*/*/fit/*/xray.json")):
        x = json.load(open(xj))
        eid = xj.parent.name
        mj = R3 / "bonly_merged" / f"{eid}.json"
        if not mj.exists() or not (SF / f"{eid}-sf.cif.gz").exists() or len(x["sites"]) > 3:
            continue
        d = json.load(open(mj))
        if d.get("error") or not d.get("ours_b") or set(d["ours_b"]) != set(x["sites"]):
            continue
        r = d["resolution"]
        if r > 3:
            cand["3-3.5" if r < 3.5 else "3.5-4" if r < 4 else "4+"].append((eid, xj.parents[2]))
    items = []
    for band, v in cand.items():
        for k in rng.permutation(len(v))[: a.n // 3]:
            items.append(v[k])
    diffs, bad = [], 0
    for eid, chunk in items:
        dest = Path(a.work) / eid
        shutil.rmtree(dest, ignore_errors=True)
        fit = dest / "fit"
        (fit / eid).mkdir(parents=True)
        rows = []
        for f in sorted((chunk / "fit").glob("results*.jsonl")):
            rows += [json.loads(l) for l in open(f) if json.loads(l)["entry"] == eid]
        names = sorted(r["name"] for r in rows)
        for r in rows:
            r["result"].pop("xray", None)
            for ext in ("json", "pdb"):
                shutil.copy(chunk / "fit" / eid / f"{r['name']}.{ext}", fit / eid / f"{r['name']}.{ext}")
        # the site files of the archive carry B = 30 already
        with open(fit / "results.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        man = next(json.loads(l) for l in open(chunk / "manifest.jsonl") if json.loads(l)["entry"] == eid)
        cif = MIRROR / eid[1:3].lower() / f"{eid}.cif.gz"
        prep = sfdata.prepare(SF / f"{eid}-sf.cif.gz", cif, dest / "sf", cfg.servalcat)
        man.update(cif=str(cif), **{k: prep[k] for k in ("sf", "sf_labin", "free_flag")})
        (dest / "manifest.jsonl").write_text(json.dumps(man) + "\n")
        refine(dest / "manifest.jsonl", fit, cfg, jobs=1, log=lambda *_: None)
        describe(fit, dest / "manifest.jsonl", None, log=lambda *_: None)
        merge(fit, cfg, dest / "manifest.jsonl")
        ref = json.load(open(R3 / "bonly_merged" / f"{eid}.json"))["ours_b"]
        worst = 0.0
        for n in names:
            bj = fit / eid / f"{n}.b.json"
            if not bj.exists():
                print(eid, n, "no b.json", (fit / eid / "xray.json").read_text()[:300])
                bad += 1
                continue
            new = json.load(open(bj))["atoms"]
            for path, atoms in ref[n].items():
                for at, b in atoms.items():
                    diffs.append(abs(new[path][at] - b))
                    worst = max(worst, diffs[-1])
        print(eid, len(names), "sites, largest B difference", f"{worst:.2f}", flush=True)
    d = np.array(diffs)
    print(f"{len(items)} entries, {len(d)} atoms: median |dB| {np.median(d):.3f}, 99% {np.percentile(d, 99):.2f}, max {d.max():.2f}; {bad} sites without B")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("anchor")
    s.add_argument("--n", type=int, default=400)
    b = sub.add_parser("bonly")
    b.add_argument("--archive", required=True)
    b.add_argument("--work", required=True)
    b.add_argument("--n", type=int, default=9)
    b.add_argument("--monlib", default=os.path.expanduser("~/scratch/monlib/monomers"))
    a = ap.parse_args()
    anchor(a) if a.cmd == "anchor" else bonly(a)
