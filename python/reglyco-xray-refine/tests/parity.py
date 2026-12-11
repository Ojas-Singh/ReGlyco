"""Parity of the extracted step with the stage that made the PDB-wide database.

    python tests/parity.py select --archive <root> --n 30 --out parity_sites.json
    python tests/parity.py run --archive <root> --sites parity_sites.json --work <dir> [--mirror ~/reglyco-data/pdbwide/mmcif] [--sf-cache <dir>]

<root> holds extracted chunk archives of the database runs, `<root>/<run>/<chunk>/{manifest.jsonl,fit/...}`. For each selected
entry the pre-stage state is rebuilt from the archive (the first pass of every site: `<name>.engine.json/pdb` and its row of
`engine.jsonl`, or, for a site the stage reverted, the site files as they are), the step is run, and what it wrote is compared
with what the archive holds.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import gemmi
import numpy as np

from reglyco_xray_refine import Settings, sfdata
from reglyco_xray_refine.merge import merge
from reglyco_xray_refine.pipeline import describe, refine


def entries_of(root: Path):
    for xj in sorted(root.glob("*/*/fit/*/xray.json")):
        run, chunk, _, eid, _ = xj.relative_to(root).parts
        yield run, chunk, eid, xj


def usable(chunk_dir: Path, eid: str, x: dict) -> bool:
    """An entry whose every site the stage refined (or reverted) with a first pass in the archive."""
    d = chunk_dir / "fit" / eid
    if x.get("status") != "ok" or not x.get("resolution"):
        return False
    if not any("asn_link" in d for d in x.get("refinement", {}).get("dictionaries", [])):  # the run before the link esd of round 2
        return False
    for n, s in x["sites"].items():
        if s["status"] == "refined":
            if not (d / f"{n}.engine.json").exists():
                return False
        elif not any(k in x and n in x[k] for k in ("link_reverted", "geometry_reverted")):
            return False
    return bool(x["sites"])


def select(a):
    root = Path(a.archive)
    by_band = {"<2": [], "2-2.5": [], "2.5-3": []}
    seen = set()
    for run, chunk, eid, xj in sorted(entries_of(root), key=lambda t: (t[2], t[0] != "v2asn2")):  # the later run's entry only
        if eid in seen:
            continue
        x = json.load(open(xj))
        if not usable(root / run / chunk, eid, x):
            continue
        sf = Path(a.sf_cache) / f"{eid}-sf.cif.gz"
        if not sf.exists():
            continue
        seen.add(eid)
        r = x["resolution"]
        by_band["<2" if r < 2 else "2-2.5" if r < 2.5 else "2.5-3"].append(dict(run=run, chunk=chunk, entry=eid, resolution=r, sites=sorted(x["sites"]),
                                                                              reverted=sorted(set(x.get("link_reverted", [])) | set(x.get("geometry_reverted", [])))))
    rng = np.random.default_rng(0)
    pick = []
    per = {"<2": a.n // 3, "2-2.5": a.n // 3, "2.5-3": a.n - 2 * (a.n // 3)}
    for band, items in by_band.items():
        items.sort(key=lambda i: (len(i["sites"]), i["entry"]))
        small = [i for i in items if len(i["sites"]) <= 3]
        rev = [i for i in items if i["reverted"] and len(i["sites"]) <= 6]
        chosen, n_sites = [], 0
        pool = rev[:2] + [small[k] for k in rng.permutation(len(small))]
        for i in pool:
            if n_sites >= per[band]:
                break
            if i not in chosen:
                chosen.append(i)
                n_sites += len(i["sites"])
        pick += chosen
    json.dump(pick, open(a.out, "w"), indent=1)
    print(len(pick), "entries", sum(len(i["sites"]) for i in pick), "sites")


def build_case(root: Path, item: dict, dest: Path, mirror: Path, sf_cache: Path, cfg: Settings):
    chunk = root / item["run"] / item["chunk"]
    eid = item["entry"]
    fit = dest / "fit"
    (fit / eid).mkdir(parents=True, exist_ok=True)
    first = {json.loads(l)["name"]: json.loads(l) for l in open(chunk / "fit" / "engine.jsonl")}
    rows = {}
    for f in sorted((chunk / "fit").glob("results*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["entry"] == eid:
                rows[r["name"]] = r
    out = []
    src = chunk / "fit" / eid
    for n in item["sites"]:
        if (src / f"{n}.engine.json").exists():
            shutil.copy(src / f"{n}.engine.json", fit / eid / f"{n}.json")
            shutil.copy(src / f"{n}.engine.pdb", fit / eid / f"{n}.pdb")
            row = first[n]
        else:  # reverted: the first pass is the model
            shutil.copy(src / f"{n}.json", fit / eid / f"{n}.json")
            shutil.copy(src / f"{n}.pdb", fit / eid / f"{n}.pdb")
            row = json.loads(json.dumps(rows[n]))
            row["result"].pop("xray", None)
        out.append(row)
    with open(fit / "results.jsonl", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    man = next(json.loads(l) for l in open(chunk / "manifest.jsonl") if json.loads(l)["entry"] == eid)
    cif = mirror / eid[1:3].lower() / f"{eid}.cif.gz"
    prep = sfdata.prepare(sf_cache / f"{eid}-sf.cif.gz", cif, dest / "sf", cfg.servalcat)
    man.update(cif=str(cif), **{k: prep[k] for k in ("sf", "sf_labin", "free_flag")})
    man["sites"] = [s for s in man["sites"] if s.get("name") in item["sites"]]
    manifest = dest / "manifest.jsonl"
    manifest.write_text(json.dumps(man) + "\n")
    return manifest, fit, chunk / "fit" / eid


def close(a, b, tol):
    return a is None and b is None or (a is not None and b is not None and abs(a - b) <= tol)


def compare(item, fit: Path, archived: Path, cfg: Settings) -> list[str]:
    eid = item["entry"]
    problems = []
    new = json.load(open(fit / eid / "xray.json"))
    old = json.load(open(archived / "xray.json"))
    if new["status"] != old["status"]:
        problems.append(f"entry status {new['status']!r} vs {old['status']!r}")
    for k in ("published", "deposit_refined", "fit_refined", "final", "fit"):
        a, b = (new.get("r") or {}).get(k), (old.get("r") or {}).get(k)
        if a and b and not (close(a["r_free"], b["r_free"], 2e-4) and close(a["r_work"], b["r_work"], 2e-4)):
            problems.append(f"R {k}: {a['r_work']:.4f}/{a['r_free']:.4f} vs {b['r_work']:.4f}/{b['r_free']:.4f}")
    rows = {json.loads(l)["name"]: json.loads(l) for l in open(fit / "results.jsonl")}
    for n in item["sites"]:
        nx, ox = new["sites"][n], old["sites"][n]
        rx = rows[n]["result"].get("xray") or {}
        if rx.get("status") != ox["status"]:
            problems.append(f"{n} row xray.status {rx.get('status')!r} vs xray.json {ox['status']!r}")
        for k in ("status", "choice", "chemistry_changed", "density_prefers_deposit"):
            if nx.get(k) != ox.get(k):
                problems.append(f"{n} xray.{k}: {nx.get(k)!r} vs {ox.get(k)!r}")
        if nx.get("status") == "not refined" and nx.get("reason") != ox.get("reason"):
            problems.append(f"{n} reason: {nx.get('reason')!r} vs {ox.get('reason')!r}")
        for k in ("d_cc", "cc", "cc_deposit"):
            if not close(nx.get(k), ox.get(k), 2e-3):
                problems.append(f"{n} {k}: {nx.get(k)} vs {ox.get(k)}")
        # coordinates
        pa, pb = fit / eid / f"{n}.pdb", archived / f"{n}.pdb"
        A = [(l[12:16], l[17:20], l[21], l[22:27], np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]), float(l[60:66]))
             for l in open(pa) if l.startswith(("ATOM", "HETATM"))]
        B = [(l[12:16], l[17:20], l[21], l[22:27], np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]), float(l[60:66]))
             for l in open(pb) if l.startswith(("ATOM", "HETATM"))]
        if [x[:4] for x in A] != [x[:4] for x in B]:
            problems.append(f"{n} atoms differ ({len(A)} vs {len(B)})")
            continue
        rms = float(np.sqrt(np.mean([np.sum((x[4] - y[4]) ** 2) for x, y in zip(A, B)])))
        db = max(abs(x[5] - y[5]) for x, y in zip(A, B))
        if rms > 0.05:
            problems.append(f"{n} coordinates rmsd {rms:.3f} A")
        if db > 3.0 and not all(abs(x[5] - 30.0) < 1e-6 for x in B):  # B = 30 in the archive: the B-factor rule is newer
            problems.append(f"{n} B differs by up to {db:.1f}")
    return problems


def run(a):
    root = Path(a.archive)
    cfg = Settings()
    if a.monlib:
        cfg.monlib = a.monlib
    items = json.load(open(a.sites))
    if a.only:
        items = [i for i in items if i["entry"] in a.only]
    work = Path(a.work)
    bad = 0
    summary = []
    for item in items:
        dest = work / item["entry"]
        shutil.rmtree(dest, ignore_errors=True)
        manifest, fit, archived = build_case(root, item, dest, Path(a.mirror), Path(a.sf_cache), cfg)
        refine(manifest, fit, cfg, jobs=1, log=lambda *_: None)
        describe(fit, manifest, None, log=lambda *_: None)
        merge(fit, cfg, manifest)
        problems = compare(item, fit, archived, cfg)
        summary.append(dict(entry=item["entry"], resolution=item["resolution"], sites=len(item["sites"]), problems=problems))
        print(item["entry"], item["resolution"], len(item["sites"]), "sites", "OK" if not problems else problems, flush=True)
        bad += bool(problems)
    json.dump(summary, open(work / "parity-summary.json", "w"), indent=1)
    print(f"{len(items) - bad}/{len(items)} entries match")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--archive", required=True)
    s.add_argument("--sf-cache", default=os.path.expanduser("~/reglyco-data/pdbwide/validation/xray3/sf"))
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--archive", required=True)
    r.add_argument("--sites", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--mirror", default=os.path.expanduser("~/reglyco-data/pdbwide/mmcif"))
    r.add_argument("--sf-cache", default=os.path.expanduser("~/reglyco-data/pdbwide/validation/xray3/sf"))
    r.add_argument("--monlib", default=os.path.expanduser("~/scratch/monlib/monomers"))
    r.add_argument("--only", action="append", default=[])
    a = ap.parse_args()
    if a.cmd == "select":
        select(a)
    else:
        sys.exit(1 if run(a) else 0)
