"""The steps in order: refine (servalcat, CPU) -> describe -> merge, for the entries of a manifest."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import describe as describe_mod
from .merge import merge
from .refine import read_rows, refine_entry
from .settings import Settings
from .version import citation


def read_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def refine(manifest: Path, fit: Path, cfg: Settings, jobs: int = 4, only=(), redo=False, keep=False, timeout=3600, entry_timeout=3 * 3600,
           work: Path | None = None, log=print) -> list[dict]:
    """Step 1 for every X-ray entry of the manifest (optionally only `only`): <fit>/<entry>/xray.json, refined.cif.gz and, per
    refined site, <name>.final.json (or <name>.b.json beyond the resolution limit). Each entry runs in a process of its own."""
    manifest, fit = Path(manifest).resolve(), Path(fit).resolve()
    entries = [e for e in read_manifest(manifest) if str(e.get("method", "X-ray")).lower().startswith("x") and (not only or e["entry"] in only)]
    todo = [e for e in entries if redo or not (fit / e["entry"] / "xray.json").exists()]
    log(f"{len(entries)} X-ray entries, {len(todo)} to do, {jobs} at a time")
    work = Path(work).resolve() if work else fit / "xray-work"
    cfg_json = json.dumps({k: v for k, v in vars(cfg).items()})

    def one(e):
        task = work / f"{e['entry']}.task.json"
        task.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(entry=e, settings=json.loads(cfg_json)), open(task, "w"))
        cmd = [sys.executable, "-m", "reglyco_xray_refine", "entry", "--task", str(task), "--fit", str(fit), "--work", str(work / e["entry"]),
               "--timeout", str(timeout)] + (["--keep"] if keep else [])
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=entry_timeout)
            err = r.stderr.strip().splitlines()[-1] if r.returncode != 0 and r.stderr.strip() else None
        except subprocess.TimeoutExpired:
            err = f"longer than {entry_timeout} s"
        task.unlink(missing_ok=True)
        path = fit / e["entry"] / "xray.json"
        if err or not path.exists():
            out = dict(entry=e["entry"], status=f"failed: {err or 'no result'}", sites={s["name"]: dict(status="not refined", reason="failed") for s in e["sites"] if s.get("name")})
            path.parent.mkdir(parents=True, exist_ok=True)
            json.dump(out, open(path, "w"), indent=1)
            if not keep:
                shutil.rmtree(work / e["entry"], ignore_errors=True)
        return json.load(open(path))

    done, t = [], time.time()
    with ThreadPoolExecutor(jobs) as pool:
        for n, f in enumerate(as_completed([pool.submit(one, e) for e in todo]), 1):
            o = f.result()
            done.append(o)
            sites, r = o.get("sites", {}), o.get("r")
            text = f"R-free {r['published']['r_free']:.4f} -> {r['final']['r_free']:.4f}" if r and r["published"]["r_free"] is not None else ""
            log(f"[{n}/{len(todo)}] {o['entry']} {o['status']}; {sum(s['status'] == 'refined' for s in sites.values())}/{len(sites)} sites, "
                f"deposit kept at {sum(s.get('choice') == 'deposit' for s in sites.values())}; {text} {o.get('seconds', {}).get('total', 0):.0f} s")
    log(f"done in {time.time() - t:.0f} s")
    return done


def describe(fit: Path, manifest: Path, command: str | None = None, log=print, entries=None) -> int:
    """Step 2: final rows of the refined models. `command` (a shell command, `{manifest}` and `{fit}` replaced) is the fitting
    engine's own describer: it reads <fit>/<entry>/<name>.final.json and writes final*.jsonl, <name>.final.pdb and
    <name>.final.report.json. Without it the Python describer of this package is used."""
    if command:
        cmd = command.format(manifest=shlex.quote(str(manifest)), fit=shlex.quote(str(fit)))
        log("describe: " + cmd)
        subprocess.run(cmd, shell=True, check=True, env={**os.environ, "PDBWIDE_FINAL": "1"})
        return len(list(fit.glob("*/*.final.json")))
    return describe_mod.describe(fit, read_rows(fit), entries)


def run(manifest: Path, fit: Path, cfg: Settings, describe_cmd: str | None = None, log=print, **kw):
    """All three steps; returns (merge counts, citation)."""
    refine(manifest, fit, cfg, log=log, **kw)
    only = set(kw.get("only") or ())
    describe(fit, manifest, describe_cmd, log=log, entries=only)
    count = merge(fit, cfg, manifest, only)
    log("merged: " + ("; ".join(f"{k} {v}" for k, v in sorted(count.items())) or "nothing to do"))
    for e in only or {x["entry"] for x in read_manifest(manifest)}:  # one record per entry: runs for other entries may share the folder
        if (fit / e).is_dir():
            (fit / e / "xray-version.json").write_text(json.dumps(dict(citation=citation(), settings=cfg.as_dict()), indent=1))
    return count, citation()
