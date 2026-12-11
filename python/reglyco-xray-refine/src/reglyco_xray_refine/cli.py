"""Command line: reglyco-xray-refine {run,refine,describe,merge,summary,prepare,anchor-b,version}."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import bfactors, pipeline, sfdata
from .merge import merge, summary
from .refine import read_model, read_rows, refine_entry
from .settings import Settings
from .version import MONLIB_COMMIT, RECIPE, SERVALCAT, VERSION, citation


def _settings(a) -> Settings:
    cfg = Settings()
    for k in ("servalcat", "monlib", "limit", "ring_esd", "asn_link_esd", "cycles", "margin"):
        if getattr(a, k, None) is not None:
            setattr(cfg, k, getattr(a, k))
    if getattr(a, "no_b_only", False):
        cfg.b_only = False
    if getattr(a, "no_anchor_b", False):
        cfg.anchor_b = False
    if getattr(a, "no_link_revert", False):
        cfg.link_revert = False
    return cfg


def _check_tools(cfg: Settings):
    if not cfg.monlib or not (Path(cfg.monlib) / "list" / "mon_lib_list.cif").exists():
        sys.exit("the CCP4 monomer library is needed: --monlib <path to the monomers folder> or REGLYCO_MONLIB "
                 f"(git MonomerLibrary/monomers at {MONLIB_COMMIT[:8]})")
    if not shutil.which(cfg.servalcat) and not Path(cfg.servalcat).exists():
        sys.exit("servalcat not found: pip install servalcat==" + SERVALCAT + " or --servalcat <path>")
    out = subprocess.run([cfg.servalcat, "--version"], capture_output=True, text=True).stdout
    if SERVALCAT not in out.split("with")[0]:
        print(f"warning: servalcat {out.split(' with')[0].strip()} is not the pinned {SERVALCAT}; results may differ", file=sys.stderr)


def _common(p, tools=True):
    if tools:
        p.add_argument("--servalcat")
        p.add_argument("--monlib", help="CCP4 monomer library, the `monomers` folder (or REGLYCO_MONLIB)")
        p.add_argument("--limit", type=float, help="resolution (A) beyond which only B-factors are refined (default 3.0)")
        p.add_argument("--ring-esd", dest="ring_esd", type=float)
        p.add_argument("--asn-link-esd", dest="asn_link_esd", type=float)
        p.add_argument("--no-b-only", action="store_true", help="entries beyond the limit are not refined at all")
        p.add_argument("--no-anchor-b", action="store_true", help="no anchor-residue B for glycans without B-factors")
        p.add_argument("--no-link-revert", action="store_true")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reglyco-xray-refine", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="refine, describe and merge for the entries of a manifest")
    r.add_argument("--manifest", type=Path, required=True)
    r.add_argument("--fit", type=Path, required=True, help="ReGlyco Fit's output folder (results*.jsonl, <entry>/<site>.json/.pdb)")
    r.add_argument("--entry", action="append", default=[], help="only this entry (repeatable)")
    r.add_argument("--deposit", type=Path, help="deposited mmCIF/PDB of --entry (when the manifest has no `cif`)")
    r.add_argument("--sf", type=Path, help="structure factors of --entry: the PDB's <ID>-sf.cif[.gz] or an MTZ file")
    r.add_argument("--describe-cmd", help="the fitting engine's describer, a shell command with {manifest} and {fit}; default: built-in")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--redo", action="store_true")
    r.add_argument("--keep", action="store_true", help="keep the working files")
    r.add_argument("--work", type=Path)
    _common(r)

    for name in ("refine", "describe", "merge"):
        s = sub.add_parser(name)
        s.add_argument("--manifest", type=Path, required=True)
        s.add_argument("--fit", type=Path, required=True)
        if name == "refine":
            s.add_argument("--jobs", type=int, default=4)
            s.add_argument("--redo", action="store_true")
            s.add_argument("--keep", action="store_true")
            s.add_argument("--work", type=Path)
            s.add_argument("--entry", action="append", default=[])
        if name != "refine":
            s.add_argument("--entry", action="append", default=[])
        if name == "describe":
            s.add_argument("--describe-cmd")
        _common(s, tools=name != "describe")

    e = sub.add_parser("entry", help=argparse.SUPPRESS)
    e.add_argument("--task", type=Path, required=True)
    e.add_argument("--fit", type=Path, required=True)
    e.add_argument("--work", type=Path, required=True)
    e.add_argument("--timeout", type=int, default=3600)
    e.add_argument("--keep", action="store_true")

    sm = sub.add_parser("summary")
    sm.add_argument("--fit", type=Path, required=True)
    sm.add_argument("--json", type=Path)

    pr = sub.add_parser("prepare", help="structure factors of an entry -> manifest fields (sf, sf_labin, free_flag)")
    pr.add_argument("--sf", type=Path, required=True)
    pr.add_argument("--deposit", type=Path, required=True)
    pr.add_argument("--work", type=Path, required=True)
    pr.add_argument("--servalcat")

    ab = sub.add_parser("anchor-b", help="glycan B-factors from the anchor residue (any model, cryo-EM too)")
    ab.add_argument("--deposit", type=Path, required=True)
    ab.add_argument("--site", required=True, help='the anchor residue in the deposit, "A:123" or "A:123B"')
    ab.add_argument("pdb", type=Path, nargs="+", help="site PDB files (changed in place unless --out)")
    ab.add_argument("--out", type=Path)

    sub.add_parser("version")
    a = ap.parse_args(argv)

    if a.cmd == "version":
        print(citation())
        print(json.dumps(dict(version=VERSION, recipe=RECIPE, servalcat=SERVALCAT, monlib=MONLIB_COMMIT, settings=Settings().as_dict())))
        return
    if a.cmd == "entry":
        task = json.load(open(a.task))
        cfg = Settings(**task["settings"])
        refine_entry(task["entry"], read_rows(a.fit.resolve()), a.fit.resolve(), a.work.resolve(), a.timeout, a.keep, cfg)
        return
    if a.cmd == "summary":
        print(summary(a.fit, a.json))
        return
    if a.cmd == "prepare":
        out = sfdata.prepare(a.sf, a.deposit, a.work, a.servalcat or Settings().servalcat)
        print(json.dumps(out, indent=1))
        return
    if a.cmd == "anchor-b":
        b = bfactors.anchor_b(a.deposit, a.site)
        if b is None:
            sys.exit(f"no residue {a.site} in {a.deposit}")
        for p in a.pdb:
            text = p.read_text()
            if not bfactors.has_default_b(text):
                print(f"{p}: has B-factors, left alone")
                continue
            (a.out or p).write_text(bfactors.set_b_all(text, b))
            print(f"{p}: every atom B = {b:.2f}")
        return

    cfg = _settings(a)
    manifest, fit = a.manifest.resolve(), a.fit.resolve()
    if a.cmd == "describe":
        print(pipeline.describe(fit, manifest, a.describe_cmd, entries=set(a.entry or ())), "sites described")
        return
    _check_tools(cfg)
    if a.cmd in ("run", "refine") and getattr(a, "deposit", None):
        if len(a.entry) != 1 or not a.sf:
            sys.exit("--deposit needs exactly one --entry and --sf")
        rows = pipeline.read_manifest(manifest)
        rows = [{**x, "cif": str(a.deposit.resolve()), **sfdata.prepare(a.sf, a.deposit, (a.work or fit / "xray-work") / a.entry[0] / "sf", cfg.servalcat)}
                if x["entry"] == a.entry[0] else x for x in rows]
        manifest = fit / f"xray-manifest.{a.entry[0]}.jsonl"  # one per entry: runs for other entries share the folder
        manifest.write_text("".join(json.dumps(x) + "\n" for x in rows if x["entry"] == a.entry[0]))
    kw = dict(jobs=a.jobs, only=set(a.entry or ()), redo=a.redo, keep=a.keep, work=a.work) if a.cmd in ("run", "refine") else {}
    if a.cmd == "run":
        count, cite = pipeline.run(manifest, fit, cfg, a.describe_cmd, **kw)
        print(cite)
    elif a.cmd == "refine":
        pipeline.refine(manifest, fit, cfg, **kw)
    elif a.cmd == "merge":
        count = merge(fit, cfg, manifest, set(a.entry or ()))
        print("merged:", "; ".join(f"{k} {v}" for k, v in sorted(count.items())) or "nothing to do")


if __name__ == "__main__":
    main()
