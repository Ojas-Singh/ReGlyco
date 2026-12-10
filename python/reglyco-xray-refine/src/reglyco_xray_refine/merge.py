"""Merging the refined models into the fit's output, reverting what the refinement spoiled, and the summary."""
from __future__ import annotations

import collections
import contextlib
import fcntl
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from . import bfactors
from .settings import Settings
from .site_model import link_outside

def read_lines(path):
    for line in open(path):
        try:
            yield json.loads(line)
        except ValueError:
            pass


def write_lines(path: Path, rows, mode="w"):
    tmp = path.with_name(path.name + ".part")
    if mode == "a" and path.exists():
        shutil.copy(path, tmp)
    with open(tmp, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


LINK_REASON = "the refinement left the link to the protein outside its range: the first pass is the model"
GEOM_REASON = "the refinement stretched the glycan's covalent geometry: the first pass is the model"


def geometry_off(result, cfg: Settings) -> bool | None:
    """Whether a row's model has its bonds or 1-3 distances beyond `geom_bond` / `geom_13` rms from the ideal values."""
    c = ((result or {}).get("comparison") or {}).get("fit") or {}
    if not cfg.geom_bond or c.get("bond_rmsd") is None:
        return None
    return c["bond_rmsd"] > cfg.geom_bond or (cfg.geom_13 > 0 and (c.get("one_three_rmsd") or 0) > cfg.geom_13)


def _anchor_sites(manifest: Path | None) -> dict:
    """{site name: (deposit path, site, rename)} from the manifest, for the anchor B rule."""
    out = {}
    if manifest and Path(manifest).exists():
        for line in open(manifest):
            e = json.loads(line)
            for s in e.get("sites", []):
                if s.get("name") and e.get("cif"):
                    out[s["name"]] = (e["cif"], s.get("site") or s.get("auth_site"), s.get("rename"))
    return out


def set_site_b(d: Path, name: str, anchors: dict, cfg: Settings) -> dict | None:
    """B-factors into <d>/<name>.pdb of a site whose model no coordinate refinement gave B-factors: the B-only refinement's
    (`<name>.b.json`, written by `refine` for entries beyond the resolution limit), else the anchor residue's. Returns what
    was done for `result.xray.b_factors`, or None (a model with other B-factors, or no source, is left alone)."""
    pdb = d / f"{name}.pdb"
    if not pdb.exists() or not bfactors.has_default_b(bfactors.read_text(pdb)):
        return None
    text = pdb.read_text()
    bj = d / f"{name}.b.json"
    if bj.exists():
        naming = json.load(open(d / f"{name}.json"))["fit"]["naming"]
        new = bfactors.set_b_atoms(text, naming, json.load(open(bj))["atoms"])
        if new is not None:
            pdb.write_text(new)
            return dict(source="b-only")
    if cfg.anchor_b and name in anchors and anchors[name][1]:
        cif, site, rename = anchors[name]
        try:
            b = bfactors.anchor_b(cif, site, rename)
        except (OSError, ValueError, RuntimeError):
            b = None
        if b is not None:
            pdb.write_text(bfactors.set_b_all(text, b))
            return dict(source="anchor", b=b)
    return None


@contextlib.contextmanager
def _locked(fit: Path):
    """One merge at a time in a folder: it rewrites the rows files, which other entries' runs share."""
    with open(fit / ".xray-merge.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def merge(fit: Path, cfg: Settings, manifest: Path | None = None, entries=None) -> collections.Counter:
    """The final models take the place of the fits, and glycans without B-factors get them. Safe to run again: a row with
    `result.xray` is done. `entries`: only the rows of these entries (runs for different entries may share the folder)."""
    with _locked(fit):
        return _merge(fit, cfg, manifest, set(entries or ()))


def _merge(fit: Path, cfg: Settings, manifest: Path | None, entries: set) -> collections.Counter:
    anchors = _anchor_sites(manifest)
    final = {r["name"]: r for f in sorted(fit.glob("final*.jsonl")) for r in read_lines(f) if "name" in r}
    notes = {}  # per entry: what the refinement wrote about its sites
    count = collections.Counter()
    first = []
    for f in sorted(fit.glob("results*.jsonl")):
        out = []
        for row in read_lines(f):
            res = row.get("result")
            if (not str(row.get("method", "")).lower().startswith("x") or row.get("status") != "ok" or not isinstance(res, dict) or "xray" in res
                    or (entries and row.get("entry") not in entries)):
                out.append(row)
                continue
            name, d = row["name"], fit / row["entry"]
            new = final.get(name)
            files = {"json": d / f"{name}.final.report.json", "pdb": d / f"{name}.final.pdb"}
            moved = all((d / f"{name}.engine.{k}").exists() for k in files)  # a merge that stopped half way
            link_off = cfg.link_revert and link_outside((new or {}).get("result", {}).get("link") if isinstance((new or {}).get("result"), dict) else None) \
                and link_outside(res.get("link")) is False
            geom_off = isinstance((new or {}).get("result"), dict) and geometry_off(new["result"], cfg) and geometry_off(res, cfg) is False
            if new and new.get("status") == "ok" and isinstance(new.get("result"), dict) and not moved and (link_off or geom_off):
                # the refinement left the link outside the range the first pass had it within: the first pass stays the
                # model (the refined one kept beside as <name>.refined.*)
                lk, x = new["result"].get("link") or {}, new["result"].get("xray") or {}
                g = (new["result"].get("comparison") or {}).get("fit") or {}
                res["xray"] = dict(status="not refined", reason=LINK_REASON if link_off else GEOM_REASON,
                                   link_refined={"bond": lk.get("bond"), "angle": lk.get("angle")},
                                   geometry_refined={"bond_rmsd": g.get("bond_rmsd"), "one_three_rmsd": g.get("one_three_rmsd")},
                                   refined={k: x.get(k) for k in ("choice", "cc", "cc_deposit", "d_cc", "chemistry_changed", "density_prefers_deposit")})
                for k, p in files.items():
                    if p.exists():
                        os.replace(p, d / f"{name}.refined.{k}")
                b = set_site_b(d, name, anchors, cfg)
                if b:
                    res["xray"]["b_factors"] = b
                report = d / f"{name}.json"
                if report.exists():
                    doc = json.load(open(report))
                    if isinstance(doc.get("summary"), dict):
                        doc["summary"]["xray"] = res["xray"]
                        json.dump(doc, open(report, "w"))
                xp = d / "xray.json"
                if xp.exists():
                    xr = json.load(open(xp))
                    if name in (xr.get("sites") or {}):
                        xr["sites"][name] = dict(res["xray"])
                    key = "link_reverted" if link_off else "geometry_reverted"
                    xr[key] = sorted(set(xr.get(key, [])) | {name})
                    json.dump(xr, open(xp, "w"), indent=1)
                    notes.pop(row["entry"], None)
                out.append(row)
                count["not refined: " + ("link outside" if link_off else "geometry stretched") + " after the refinement (first pass kept)"] += 1
                continue
            if new and new.get("status") == "ok" and isinstance(new.get("result"), dict) and (moved or all(p.exists() for p in files.values())):
                for k, p in files.items():
                    if p.exists():
                        os.replace(d / f"{name}.{k}", d / f"{name}.engine.{k}")
                        os.replace(p, d / f"{name}.{k}")
                first.append(row)
                out.append(new)
                count["refined, " + str(new["result"].get("xray", {}).get("choice"))] += 1
                continue
            if row["entry"] not in notes:
                p = d / "xray.json"
                notes[row["entry"]] = json.load(open(p)).get("sites", {}) if p.exists() else None
            site = (notes[row["entry"]] or {}).get(name)
            if notes[row["entry"]] is None:
                reason = "no refinement"
            elif new and new.get("status") != "ok":
                reason = f"the final model could not be read back: {str(new.get('error') or new.get('result') or new.get('status'))[:200]}"
            elif site is None or site.get("status") == "refined":
                reason = "the final model was not read back"
            else:
                reason = site.get("reason", "?")
            res["xray"] = dict(status="not refined", reason=reason)
            b = set_site_b(d, name, anchors, cfg)
            if b:
                res["xray"]["b_factors"] = b
            report = d / f"{name}.json"
            if report.exists():
                doc = json.load(open(report))
                if isinstance(doc.get("summary"), dict):
                    doc["summary"]["xray"] = res["xray"]
                    tmp = report.with_name(report.name + ".part")
                    json.dump(doc, open(tmp, "w"))
                    os.replace(tmp, report)
            out.append(row)
            count["not refined: " + re.sub(r"^(the final model could not be read back|failed|deposit|fit): .*", r"\1", reason)] += 1
        write_lines(f, out)
    if first:
        write_lines(fit / "engine.jsonl", first, "a")
    for e in sorted(entries) or [""]:
        for pattern in (f"{e or '*'}/*.final.json", f"{e or '*'}/*.final.pdb", f"{e or '*'}/*.final.report.json", f"{e or '*'}/xray.*.failed",
                        f"final.{e}.jsonl" if e else "final*.jsonl"):
            for p in fit.glob(pattern):
                p.unlink()
    return count


BANDS = ((0, 2.0), (2.0, 2.5), (2.5, 3.0001), (3.0001, 99))


def summary(fit: Path, json_out: Path | None = None) -> str:
    """The table of the stage over a folder of entries, as text."""
    lines = []
    print = lines.append  # noqa: A001
    docs = [json.load(open(p)) for p in sorted(fit.glob("*/xray.json"))]
    status = collections.Counter(re.sub(r"(:[^:]*):.*", r"\1", d["status"]) for d in docs)
    sites = [(d, n, s) for d in docs for n, s in d.get("sites", {}).items()]
    print(f"{len(docs)} X-ray entries: " + "; ".join(f"{k} {v}" for k, v in status.most_common()))
    kind = collections.Counter(("refined, " + s["choice"] + (" (density prefers the deposit)" if s["choice"] == "fit" and s.get("density_prefers_deposit") else ""))
                               if s["status"] == "refined" else "not refined: " + re.sub(r"(:[^:]*):.*", r"\1", s.get("reason", "?")) for _, _, s in sites)
    print(f"{len(sites)} sites: " + "; ".join(f"{k} {v}" for k, v in kind.most_common()))
    scored = [d for d in docs if d.get("r") and d["r"]["published"]["r_free"] is not None]
    rng = np.random.default_rng(0)
    labels = [k for k in ("published", "fit", "deposit refined", "fit refined", "final") if all(k in d["r"] for d in scored)]

    def line(sel, a, b):
        x = np.array([d["r"][a]["r_free"] - d["r"][b]["r_free"] for d in sel])
        boot = rng.choice(x, (4000, len(x))).mean(1)
        return f"{x.mean() * 1e4:+6.1f} [{np.percentile(boot, 2.5) * 1e4:+6.1f}, {np.percentile(boot, 97.5) * 1e4:+6.1f}] lower in {int((x < 0).sum())}/{len(x)}"

    pairs = [(a, b) for a, b in (("final", "published"), ("fit", "published"), ("fit refined", "fit"), ("fit refined", "deposit refined"), ("final", "deposit refined"))
             if a in labels and b in labels]
    print(f"R-free of the {len(scored)} refined entries with a test set (differences x 1e-4, mean [95% interval over entries]):")
    for lo, hi in BANDS + ((0, 99),):
        sel = [d for d in scored if lo <= d["resolution"] < hi]
        if not sel:
            continue
        n_sites = sum(s["status"] == "refined" for d in sel for s in d["sites"].values())
        print(f"  {lo:g} to {min(hi, 99):g} A: {len(sel)} entries, {n_sites} sites; mean " + ", ".join(f"{k} {np.mean([d['r'][k]['r_free'] for d in sel]):.4f}" for k in labels))
        for a, b in pairs:
            print(f"      {a + ' - ' + b:32s} {line(sel, a, b)}")
    kept = [(d["entry"], n, s) for d, n, s in sites if s.get("choice") == "deposit"]
    flagged = [(d["entry"], n, s) for d, n, s in sites if s.get("choice") == "fit" and s.get("density_prefers_deposit")]
    for title, rows_ in (("deposit kept", kept), ("fit kept against the density (it changed the chemistry)", flagged)):
        print(f"{title}: {len(rows_)}" + ("; " + ", ".join(f"{n} {s['d_cc']:+.3f}" for _, n, s in rows_) if rows_ else ""))
    sec = [d["seconds"] for d in docs if d.get("seconds", {}).get("servalcat fit")]
    if sec:
        cpu = sum(s["servalcat deposit"] + s["servalcat fit"] for s in sec)
        n_ref = sum(s["status"] == "refined" for _, _, s in sites)
        print(f"time: {sum(s['total'] for s in sec):.0f} s of entries ({np.median([s['total'] for s in sec]):.0f} s median, {max(s['total'] for s in sec):.0f} s longest), "
              f"{cpu:.0f} s of servalcat runs (two threads each), {cpu / max(n_ref, 1):.0f} per refined site")
    if json_out:
        json.dump(dict(entries=dict(status), sites=dict(kind), deposit_kept=[n for _, n, _ in kept], flagged=[n for _, n, _ in flagged],
                       r_free={d["entry"]: dict(resolution=d["resolution"], **{k: d["r"][k]["r_free"] for k in labels}) for d in scored}),
                  open(json_out, "w"), indent=1)
    return "\n".join(lines)
