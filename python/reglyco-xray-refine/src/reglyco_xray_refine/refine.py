"""The refinement of one entry: the deposit and the fit through the same servalcat run, the rule per site."""
from __future__ import annotations

import gzip
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

from .rfactors import Data
from .servalcat_run import clean_data, local_cc, servalcat
from .settings import Settings
from .site_model import (ASN_ATOMS, LINK_FILE, LINKS, OWN_LINKS, REFINED, Skip, _dict_sign, apply_fit, asn_link_dictionary, drop_leaving_oxygens,
                         find, heavy, plan_site, ring_dictionaries, ring_signs, selection, write_config)


def read_rows(fit: Path) -> dict:
    rows = {}
    for f in sorted(fit.glob("results*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[r["name"]] = r
    return rows


def refinement_limit(doc):
    v = [x for x in doc.sole_block().find_values("_refine.ls_d_res_high") if x not in ("?", ".")]
    return float(v[0]) if v else None


def adp_mode(aniso_share: float, resolution: float, cfg: Settings) -> str:
    """How the B factors of the refined residues are treated. A deposit with anisotropic ADPs must keep them (servalcat's
    isotropic mode would drop those of every atom); beyond `aniso_limit` they come from TLS groups, six free parameters per
    atom of the glycan fit the working reflections only, and they stay as deposited (`fix`: coordinates alone)."""
    if aniso_share <= cfg.aniso_share:
        return "iso"
    return "aniso" if resolution <= cfg.aniso_limit else "fix"


def read_model(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    for c in st[0]:  # occupancies above 1 (waters of deposits of the 1990s) stop servalcat, as in prepare.py
        for res in c:
            for a in res:
                a.occ = min(a.occ, 1.0)
    return st


def b_only(plans, model_f, work: Path, sf: str, info: dict, aniso_share: float, timeout: int, cfg: Settings, out: dict, target: Path):
    """B-factors of the glycans of an entry that is too coarse to refine coordinates: servalcat with every coordinate fixed
    and the B-factors of the residues of the fitted sites free (isotropic, or anisotropic where the deposit carries
    ANISOU; `cfg.b_cycles` cycles, all reflections, no restraint but servalcat's own). Per site <name>.b.json:
    {"source": "b-only", "atoms": {tree path: {atom name: B}}}, which `merge` writes into the site's model."""
    every = [selection(i["id"]) for p in plans for i in p["items"]]
    write_config(work / "b.yaml", [], every)
    # the glycans start at the B of a fresh model, as they did in the database (B = 30, no ANISOU), whatever the deposit's
    # residues had: ten cycles do not converge the B-factors of a poorly determined glycan, so the start matters
    model_b = model_f.clone()
    for p in plans:
        for i in p["items"]:
            _, res = find(model_b[0], i["id"])
            for a in res:
                a.b_iso = 30.0
                a.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
    model_b.make_mmcif_document().write_file(str(work / "b0.cif"))
    adp = "aniso" if aniso_share > cfg.aniso_share else "iso"  # a deposit with ANISOU keeps them: servalcat's iso mode drops every atom's
    binfo = dict(labin=info["labin"], free_flag=info["free_flag"], limit=None, hydrogens=info["hydrogens"], adp=adp, cycles=cfg.b_cycles,
                 ring_restraints=False)
    err, sec = servalcat(work, "b", work / "b0.cif", sf, binfo, work / "b.yaml", timeout, cfg)
    out["seconds"]["servalcat b-only"] = round(sec, 1)
    out["b_only"] = dict(adp=adp, cycles=cfg.b_cycles, error=err)
    if err:
        (target / "xray.b.failed").write_text(err)
        return
    refined = read_model(work / "b.mmcif")
    for p in plans:
        atoms = {}
        for i in p["items"]:
            _, res = find(refined[0], i["id"])
            if res is None:
                atoms = None
                break
            atoms[i["path"]] = {a.name: round(a.b_iso, 2) for a in heavy(res) if a.altloc in ("\0", "A")}
        if atoms is None:
            continue
        json.dump(dict(source="b-only", atoms=atoms), open(target / f"{p['name']}.b.json", "w"))
        out["sites"][p["name"]]["b_factors"] = "b-only"


def refine_entry(e: dict, rows: dict, fit: Path, work: Path, timeout: int, keep: bool, cfg: Settings) -> dict:
    """Everything for one entry; returns (and writes) <fit>/<entry>/xray.json."""
    eid = e["entry"]
    t0 = time.time()
    out = dict(entry=eid, status="ok", sites={}, notes=[], seconds={})
    out["resolution"] = e.get("resolution")  # also in the record of an entry that is not refined
    target = fit / eid
    target.mkdir(parents=True, exist_ok=True)
    for f in target.glob("xray.*.failed"):
        f.unlink()

    def done():
        out["seconds"]["total"] = round(time.time() - t0, 1)
        json.dump(out, open(target / "xray.json", "w"), indent=1)
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
        return out

    try:
        if not e.get("sf") or not Path(e["sf"]).exists():
            raise Skip("no structure factors")
        if not e.get("resolution"):
            raise Skip("no resolution")
        beyond = e["resolution"] > cfg.limit  # the glycans get B-factors only (b_only), coordinates stay as fitted
        if beyond and not cfg.b_only:
            raise Skip(f"resolution beyond {cfg.limit:g} A")
        deposit = read_model(e["cif"])
        if len(deposit) > 1:
            raise Skip("more than one model in the deposit")
        atoms = [a for ch in deposit[0] for res in ch for a in res]
        heavy_atoms = [a for a in atoms if not a.is_hydrogen()]
        labin = e["sf_labin"]
        free = e.get("free_flag")
        if free is None and labin.count(",") == 2:
            labin = labin.rsplit(",", 1)[0]
        share = sum(a.aniso.nonzero() for a in heavy_atoms) / len(heavy_atoms)
        info = dict(labin=labin, free_flag=free, limit=refinement_limit(gemmi.cif.read(e["cif"])),
                    hydrogens=len(heavy_atoms) < len(atoms), adp=cfg.adp or adp_mode(share, e["resolution"], cfg))
        out.update(resolution=e["resolution"], refinement=info)
        plans = []
        for s in e["sites"]:
            if not s.get("name"):  # recorded and not prepared (another run's sites, ...)
                continue
            row = rows.get(s["name"])
            if s.get("status") != "ok" or row is None or row.get("status") != "ok":
                out["sites"][s["name"]] = dict(status="not refined", reason="no fit")
                continue
            try:
                plans.append(plan_site(deposit[0], eid, s, row, fit, cfg.mended_is_change))
            except Skip as x:
                out["sites"][s["name"]] = dict(status="not refined", reason=str(x))
        if not plans:
            raise Skip("no site to refine")
        # two sites must not share a residue (a glycan between two asparagines is not a case here)
        seen = {}
        for p in list(plans):
            if any(k in seen for k in p["deposit"]):
                out["sites"][p["name"]] = dict(status="not refined", reason="shares a residue with another site")
                plans.remove(p)
                continue
            seen.update({k: p["name"] for k in p["deposit"]})
        work.mkdir(parents=True, exist_ok=True)
        sf = clean_data(e["sf"], labin, free, work)
        dropped = drop_leaving_oxygens(deposit, {find(deposit[0], k)[1].name for p in plans for k in p["deposit"]})
        if dropped:
            out["notes"].append(f"{dropped} linked sugars of the deposit had their anomeric O1: left out")
        model_f = deposit.clone()
        out["notes"] += apply_fit(model_f, plans)
        deposit.make_mmcif_document().write_file(str(work / "deposit.cif"))
        model_f.make_mmcif_document().write_file(str(work / "fit.cif"))
        if beyond:
            reason = f"resolution beyond {cfg.limit:g} A"
            out["status"] = f"not refined: {reason}"
            for s in (s for s in e["sites"] if s.get("name")):
                out["sites"].setdefault(s["name"], dict(status="not refined", reason=reason))
            for p in plans:
                out["sites"][p["name"]] = dict(status="not refined", reason=reason)
            b_only(plans, model_f, work, sf, info, share, timeout, cfg, out, target)
            return done()
        if cfg.ring_esd and e["resolution"] >= cfg.ring_from:
            names = {i["ccd"] for p in plans for i in p["items"]} | {find(deposit[0], k)[1].name for p in plans for k in p["deposit"]}
            # C-mannose rings are 1C4: their MAN dictionary has the other chair, so no other refined MAN may share it
            cman = {i["ccd"] for p in plans if p["anchor"] == "TRP" for i in p["items"]}
            other = {i["ccd"] for p in plans if p["anchor"] != "TRP" for i in p["items"]}
            if cman & other:
                for p in [p for p in plans if p["anchor"] == "TRP"]:
                    out["sites"][p["name"]] = dict(status="not refined", reason="C-mannose beside other mannoses of refined sites in the entry")
                    plans.remove(p)
                if not plans:
                    raise Skip("no site to refine")
                cman = set()
            signs = ring_signs(plans)
            info.update(ring_esd=cfg.ring_esd, dictionaries=ring_dictionaries(work, cfg.monlib, names, cfg.ring_esd, flipped=cman, signs=signs))
            info["ring_other_chair"] = sorted(n for n in names if n not in cman and signs.get(n, 0) != 0 and n in {
                Path(d).stem for d in info["dictionaries"]} and _dict_sign(cfg.monlib, n) not in (0, signs[n]))
            if cman:
                info["ring_1c4"] = sorted(cman)
        if cfg.asn_link_esd and any(p["anchor"] == "ASN" for p in plans):
            info.update(asn_link_esd=cfg.asn_link_esd, dictionaries=info.get("dictionaries", []) + [asn_link_dictionary(work, cfg.monlib, cfg.asn_link_esd)])
        own = sorted({LINKS[p["anchor"]][1] for p in plans if p["anchor"] in OWN_LINKS})
        if own:  # links the monomer library lacks; servalcat matches them to the LINK records like its own
            info.update(dictionaries=info.get("dictionaries", []) + [str(LINK_FILE)], links=own)
        asn = [selection(p["asn"], ASN_ATOMS) for p in plans if p["asn_atoms"]]
        every = [selection(i["id"]) for p in plans for i in p["items"]]
        fit_xyz = [selection(i["id"]) for p in plans for i in p["items"] if i["verdict"] in REFINED] + asn
        if not fit_xyz and info["adp"] == "fix":
            # a run without parameters stops servalcat (an AssertionError in its Refine)
            raise Skip("nothing to refine in the fit: no residue the map supports, and the B factors stay as deposited")
        write_config(work / "fit.yaml", fit_xyz, every + asn)
        dep_sel = [selection(k) for p in plans for k in p["deposit"]] + asn
        write_config(work / "deposit.yaml", dep_sel, dep_sel)
        with ThreadPoolExecutor(2) as pool:
            runs = {v: pool.submit(servalcat, work, v, work / f"{v}.cif", sf, info, work / f"{v}.yaml", timeout, cfg) for v in ("deposit", "fit")}
        for v, f in runs.items():
            err, sec = f.result()
            out["seconds"][f"servalcat {v}"] = round(sec, 1)
            if err:
                (target / f"xray.{v}.failed").write_text(err)
                raise Skip(f"{v}: {err}")
        t = time.time()
        refined = {v: read_model(work / f"{v}.mmcif") for v in ("deposit", "fit")}
        cc_fit = local_cc(work / "fit.mtz", refined["fit"][0], {(p["name"], i["path"]): i["id"] for p in plans for i in p["items"]})
        cc_dep = local_cc(work / "deposit.mtz", refined["deposit"][0],
                          {(p["name"], i["path"]): i["deposit"] for p in plans for i in p["items"] if i["deposit"] and i["deposit"] not in p["removed"]})
        out["seconds"]["density"] = round(time.time() - t, 1)
        final = refined["fit"].clone()
        for p in plans:
            rule = [(cc_fit[k]["cc"], cc_dep[k]["cc"]) for i in p["items"] if i["verdict"] in REFINED
                    for k in [(p["name"], i["path"])] if k in cc_fit and k in cc_dep and None not in (cc_fit[k]["cc"], cc_dep[k]["cc"])]
            d = float(np.mean([a - b for a, b in rule])) if rule else None
            prefers_deposit = d is not None and d < -cfg.margin
            choice = "deposit" if prefers_deposit and not p["changed"] else "fit"
            if choice == "deposit":
                # the same residues under the same names in both models
                for i in p["items"]:
                    _, src = find(refined["deposit"][0], i["id"])
                    have = {a.name for a in heavy(src)}
                    if src.name != i["ccd"] or any(n not in have for n, _, _ in i["atoms"]):
                        choice = "fit"
            if choice == "deposit":
                for key in [i["id"] for i in p["items"]] + [p["asn"]]:
                    _, src = find(refined["deposit"][0], key)
                    _, dst = find(final[0], key)
                    for j in range(len(dst) - 1, -1, -1):
                        del dst[j]
                    for a in src:
                        dst.add_atom(a)
            p.update(choice=choice, d_cc=d, prefers_deposit=prefers_deposit, rule=rule)
        final.setup_entities()
        # R-work and R-free of the four models
        t = time.time()
        data = Data(sf, labin, test=free, d_high=info["limit"])
        models = {"published": read_model(e["cif"]), "fit": model_f, "deposit refined": refined["deposit"], "fit refined": refined["fit"]}
        if any(p["choice"] == "deposit" for p in plans):
            models["final"] = final
        r = {}
        for label, st in models.items():
            st = st.clone()
            if not info["hydrogens"]:
                st.remove_hydrogens()
            try:
                r[label] = data.score(st)
            except RuntimeError as x:  # the R factors are a report: the refinement stands without them
                r[label] = {"r_work": None, "r_free": None, "n_work": int((~data.test).sum()), "n_free": int(data.test.sum())}
                out["notes"].append(f"no R factors of the {label} model: {x}")
        r.setdefault("final", r["fit refined"])
        out["r"] = r
        out["seconds"]["r"] = round(time.time() - t, 1)
        # per site: the final coordinates for the runner, and what happened
        for p in plans:
            source = refined["deposit" if p["choice"] == "deposit" else "fit"][0]
            residues, detail = [], []
            for i in p["items"]:
                _, res = find(final[0], i["id"])
                by_name = {a.name: a for a in heavy(res)}
                if any(n not in by_name for n, _, _ in i["atoms"]):
                    raise Skip(f"{p['name']}: the refined model lost atoms of {i['path']}")
                rows_ = [[n, *by_name[n].pos.tolist(), by_name[n].b_iso] for n, _, _ in i["atoms"]]
                moved = float(np.sqrt(np.mean([np.sum((np.array(a[1:4]) - np.array(xyz)) ** 2) for a, (_, _, xyz) in zip(rows_, i["atoms"])])))
                k = (p["name"], i["path"])
                residues.append(dict(path=i["path"], ccd=i["ccd"], atoms=rows_))
                detail.append(dict(path=i["path"], refined=i["verdict"] in REFINED, moved=round(moved, 3),
                                   b=round(float(np.mean([a[4] for a in rows_])), 2),
                                   cc=cc_fit.get(k, {}).get("cc"), cc_deposit=cc_dep.get(k, {}).get("cc"),
                                   b_deposit=cc_dep.get(k, {}).get("b")))
            asn_atoms = None
            if p["asn_atoms"]:
                _, asn_res = find(final[0], p["asn"])
                asn_atoms = {a.name: a.pos.tolist() for a in asn_res if a.name in ("CG", "OD1", "ND2")}
            link_atoms = None
            if p.get("link_atoms"):
                _, anchor_res = find(final[0], p["asn"])
                pos = {a.name: a.pos.tolist() for a in anchor_res}
                link_atoms = {n: pos[n] for n in p["link_atoms"] if n in pos}
            xray = dict(status="refined", choice=p["choice"], density_prefers_deposit=p["prefers_deposit"], d_cc=p["d_cc"],
                        cc=float(np.mean([a for a, _ in p["rule"]])) if p["rule"] else None,
                        cc_deposit=float(np.mean([b for _, b in p["rule"]])) if p["rule"] else None,
                        chemistry_changed=p["changed"], residues=detail,
                        entry=dict(test_set=free is not None, adp=info["adp"], limit=info["limit"],
                                   **{k.replace(" ", "_"): {"r_work": v["r_work"], "r_free": v["r_free"]} for k, v in r.items()},
                                   n_free=r["published"]["n_free"], n_work=r["published"]["n_work"]))
            json.dump(dict(name=p["name"], choice=p["choice"], residues=residues, asn=asn_atoms, link_atoms=link_atoms, xray=xray),
                      open(target / f"{p['name']}.final.json", "w"))
            out["sites"][p["name"]] = {k: v for k, v in xray.items() if k != "entry"}
        doc = final.make_mmcif_document()
        with gzip.open(target / "refined.cif.gz", "wt") as f:
            f.write(doc.as_string())
    except Skip as x:
        out["status"] = f"not refined: {x}"
        for s in (s for s in e["sites"] if s.get("name")):
            out["sites"].setdefault(s["name"], dict(status="not refined", reason=str(x)))
            (target / f"{s['name']}.final.json").unlink(missing_ok=True)
    except Exception as x:  # one entry must not stop the batch
        out["status"] = f"failed: {type(x).__name__}: {x}"
        for s in (s for s in e["sites"] if s.get("name")):
            out["sites"][s["name"]] = dict(status="not refined", reason=out["status"])
            (target / f"{s['name']}.final.json").unlink(missing_ok=True)
    return done()

