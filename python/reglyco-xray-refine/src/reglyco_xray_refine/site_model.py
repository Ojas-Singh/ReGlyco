"""The deposit and the fit as one model: what the fit says about a site, the deposit with the glycans of the sites
rebuilt from it, the restraint dictionaries (ring torsions, links) of the refinement."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import gemmi
import numpy as np

# the link of the root to each anchor residue: (link atom of the residue, the link, the sugar it takes or None for any
# pyranose). Anchors without a link are not refined. The links of LINK_FILE are not in the monomer library.
LINKS = {"ASN": ("ND2", "pyr-ASN", None), "SER": ("OG", "pyr-SER", None), "THR": ("OG1", "pyr-THR", None), "TRP": ("CD1", "TRP-MAN", "MAN"),
         "TYR": ("OH", "pyr-TYR", None), "CYS": ("SG", "pyr-CYS", None)}
LINK_FILE = Path(__file__).resolve().with_name("xray_links.cif")
OWN_LINKS = ("TYR", "CYS")  # anchors whose link is in LINK_FILE
LINK_ATOMS = {"ASN": "ND2", "SER": "OG", "THR": "OG1", "TYR": "OH", "TRP": "CD1", "HYP": "OD1", "LYZ": "OH", "CYS": "SG"}
LINK_MAX = 2.2  # a glycosidic bond of the fit longer than this is a broken model
REFINED = ("supported", "weak")  # verdicts of the residues whose coordinates are refined
ASN_ATOMS = ("CB", "CG", "OD1", "ND2")
ASN_LINK_RANGE = {"bond": (1.30, 1.65), "angle": (108.0, 138.0)}
CHAIR_WITHIN = 30.0  # a ring whose theta is this close to 0 or 180 deg is a chair whose sign tells which one


class Skip(Exception):
    """A site, or an entry, that does not go through the refinement; the engine's fit stays."""


def find(model, key):
    """The residue with this (chain name, number, insertion code), and the chain object that holds it."""
    name, num, icode = key
    for ch in model:
        if ch.name != name:
            continue
        for res in ch:
            if res.seqid.num == num and res.seqid.icode.strip() == icode:
                return ch, res
    return None, None


def heavy(res):
    return [a for a in res if not a.is_hydrogen()]


def site_key(text, back=None):
    m = re.match(r"(.+):(-?\d+)(\S?)$", text)
    return ((back or {}).get(m.group(1), m.group(1)), int(m.group(2)), m.group(3))


def plan_site(model, entry, site, row, fit_dir: Path, mended_is_change: bool = True) -> dict:
    """What the fit says about one site, per tree path, in the identities of the deposit."""
    name = site["name"]
    back = {w: o for o, w in (site.get("rename") or {}).items()}  # site-model chain name -> the deposit's (identity when absent)
    report = json.load(open(fit_dir / entry / f"{name}.json"))["fit"]
    fit = gemmi.read_pdb(str(fit_dir / entry / f"{name}.pdb"))
    fitted = {(ch.name, r.seqid.num, r.seqid.icode.strip()): r for ch in fit[0] for r in ch}
    result = row["result"]
    verdict = {r["path"]: r["verdict"] for r in result["residues"]}
    deposited = {}
    for x in report["deposited_residues"]:
        deposited[x["path"]] = ((back[x["id"]["chain"]], x["id"]["number"], x["id"]["insertion_code"] or ""), x["name"])
    items = []
    for x in sorted(report["naming"], key=lambda x: x["path"].count("/")):
        res = fitted.get((x["chain"], x["number"], x["insertion_code"] or ""))
        if res is None or res.name != x["ccd"]:
            raise Skip(f"the fitted model has no {x['ccd']} at {x['path']}")
        dep = deposited.get(x["path"])
        items.append(dict(path=x["path"], ccd=x["ccd"], verdict=verdict.get(x["path"], "unsupported"),
                          atoms=[(a.name, a.element.name, a.pos.tolist()) for a in heavy(res)],
                          deposit=dep[0] if dep else None, deposit_name=dep[1] if dep else None))
    paths = {i["path"] for i in items}
    asn = site_key(site["site"], back)  # the anchor residue (the asparagine of an N-glycan)
    anchor = site.get("residue") or "ASN"
    ch, res = find(model, asn)
    if res is None or res.name != anchor:
        raise Skip("no asparagine at the site in the deposit" if anchor == "ASN" else f"no {anchor} at the site in the deposit")
    if anchor not in LINKS:
        raise Skip(f"no link of a sugar to {anchor} is defined (monomer library or {LINK_FILE.name}): the fit is kept")
    root = next((i for i in items if i["path"] == "r"), None)
    if LINKS[anchor][2] and (root is None or root["ccd"] != LINKS[anchor][2]):
        raise Skip(f"the monomer library's link {LINKS[anchor][1]} takes {LINKS[anchor][2]}, not {root and root['ccd']}: the fit is kept")
    touched = [res]
    for key, _ in deposited.values():
        _, r = find(model, key)
        if r is None:
            raise Skip(f"the deposit has no residue {key}")
        touched.append(r)
    if any(a.altloc != "\0" for r in touched for a in r):
        raise Skip("alternate locations in the deposit")
    rebuilt = bool(result.get("asn") and result["asn"].get("rebuilt"))
    changed = any(i["deposit"] is None or i["deposit_name"] != i["ccd"] for i in items) or any(p not in paths for p in deposited)
    changed = changed or rebuilt or any(result.get(k) for k in ("corrections", "relinked", "added"))
    if mended_is_change:
        errors = lambda k: {(x["kind"], x.get("path")) for x in result.get(k) or [] if x["kind"] in ("acetyl", "ring", "link")}
        changed = changed or bool(errors("deposit_errors") - errors("fit_errors"))
    return dict(name=name, asn=asn, anchor=anchor, items=items, removed=[k for p, (k, _) in deposited.items() if p not in paths],
                deposit=[k for k, _ in deposited.values()], changed=changed,
                link_atoms=(result.get("link") or {}).get("atoms"),
                asn_atoms=result["asn"]["atoms"] if rebuilt else None)


def _replace_atoms(res, atoms, occ=1.0, b=30.0):
    old = {a.name: (a.b_iso, a.occ, a.aniso.elements_pdb() if a.aniso.nonzero() else None) for a in heavy(res)}
    if old:
        occ, b = float(np.mean([v[1] for v in old.values()])), float(np.mean([v[0] for v in old.values()]))
    for i in range(len(res) - 1, -1, -1):
        del res[i]
    for name, element, xyz in atoms:
        a = gemmi.Atom()
        a.name, a.element, a.pos = name, gemmi.Element(element), gemmi.Position(*xyz)
        a.b_iso, a.occ, aniso = old.get(name, (b, occ, None))
        if aniso:
            a.aniso = gemmi.SMat33f(*aniso)
        res.add_atom(a)


def apply_fit(st, plans) -> list[str]:
    """The deposit with the glycans of these sites as fitted; fills in each residue's identity in the new model."""
    model = st[0]
    notes = []
    last = {}
    for ch in model:
        for res in ch:
            last[ch.name] = max(last.get(ch.name, -10**6), res.seqid.num)
    for p in plans:
        ids = {}
        for item in p["items"]:
            if item["deposit"] is None:
                continue
            _, res = find(model, item["deposit"])
            res.name = item["ccd"]
            _replace_atoms(res, item["atoms"])
            item["id"] = ids[item["path"]] = item["deposit"]
        for item in p["items"]:  # added residues, parents first
            if item["deposit"] is not None:
                continue
            root = ids.get("r") or p["asn"]
            parent_id = ids.get(item["path"].rsplit("/", 1)[0], root)
            _, parent = find(model, parent_id)
            ch, _ = find(model, root)
            last[ch.name] += 1
            res = gemmi.Residue()
            res.name, res.seqid = item["ccd"], gemmi.SeqId(last[ch.name], " ")
            res.subchain, res.entity_type, res.entity_id, res.het_flag = parent.subchain, parent.entity_type, parent.entity_id, "H"
            b = [a.b_iso for a in heavy(parent)]
            occ = [a.occ for a in heavy(parent)]
            _replace_atoms(res, item["atoms"], occ=float(np.mean(occ)), b=float(np.mean(b)))
            ch.add_residue(res)
            item["id"] = ids[item["path"]] = (ch.name, last[ch.name], "")
        for key in p["removed"]:
            ch, res = find(model, key)
            for i in range(len(ch) - 1, -1, -1):
                if ch[i].seqid.num == key[1] and ch[i].seqid.icode.strip() == key[2]:
                    del ch[i]
        if p["asn_atoms"]:
            _, asn = find(model, p["asn"])
            for a in asn:
                if a.name in p["asn_atoms"]:
                    a.pos = gemmi.Position(*p["asn_atoms"][a.name])
        # the links of the site, from the tree
        site = set(p["deposit"]) | {p["asn"]}
        addr = lambda a: (a.chain_name, a.res_id.seqid.num, a.res_id.seqid.icode.strip())
        for i in range(len(st.connections) - 1, -1, -1):
            c = st.connections[i]
            if addr(c.partner1) in site and addr(c.partner2) in site:
                del st.connections[i]
        for n, item in enumerate(p["items"]):
            _, child = find(model, item["id"])
            if item["path"] == "r":
                parent_key, parent_atom = p["asn"], LINK_ATOMS[p.get("anchor", "ASN")]
            else:
                up, position = item["path"].rsplit("/", 1)
                parent_key, parent_atom = ids[up], f"O{position}"
            _, parent = find(model, parent_key)
            target = next((a for a in parent if a.name == parent_atom), None)
            if target is None:
                notes.append(f"{p['name']}: no {parent_atom} in the parent of {item['path']}")
                continue
            anomeric = min((a for a in child if a.name in ("C1", "C2")), key=lambda a: a.pos.dist(target.pos))
            dist = anomeric.pos.dist(target.pos)
            if dist > LINK_MAX:
                notes.append(f"{p['name']}: {item['path']} is {dist:.2f} A from its parent")
            c = gemmi.Connection()
            c.name, c.type, c.asu = f"gf{len(st.connections) + 1}", gemmi.ConnectionType.Covale, gemmi.Asu.Same
            c.partner1 = gemmi.AtomAddress(parent_key[0], gemmi.SeqId(parent_key[1], parent_key[2] or " "), parent.name, parent_atom)
            c.partner2 = gemmi.AtomAddress(item["id"][0], gemmi.SeqId(item["id"][1], item["id"][2] or " "), child.name, anomeric.name)
            st.connections.append(c)
    st.setup_entities()
    return notes


def selection(key, atoms=None):
    chain, num, icode = key
    return f"/1/{chain}/{num}{'.' + icode if icode else ''}" + (f"/{','.join(atoms)}" if atoms else "")




def write_config(path: Path, xyz: list[str], adp: list[str]):
    # no residue with density at any site: an empty list, which moves nothing (a missing one stops servalcat)
    block = lambda sel: "".join(f"\n      - '{x}'" for x in sorted(set(sel))) or " []"
    path.write_text(f"refine:\n  atom_selection:\n    xyz:\n      include:{block(xyz)}\n    adp:\n      include:{block(adp)}\n")


def drop_leaving_oxygens(st, names) -> int:
    """Removes the anomeric hydroxyl oxygen that some deposits keep on a linked sugar (O1 with C1 bonded to another
    residue): the link takes its place, and servalcat stops at an atom the linked monomer does not have."""
    model = st[0]
    ns = gemmi.NeighborSearch(model, st.cell, 3.0).populate(include_h=False)
    doomed = []
    for ci, ch in enumerate(model):
        for ri, res in enumerate(ch):
            if res.name not in names:
                continue
            c1, o1 = res.find_atom("C1", "*"), res.find_atom("O1", "*")
            if c1 is None or o1 is None:
                continue
            for mark in ns.find_atoms(c1.pos, "\0", radius=1.9):
                if (mark.chain_idx, mark.residue_idx) != (ci, ri) and mark.to_cra(model).atom.element.name in ("N", "O", "S", "C"):
                    doomed.append(res)
                    break
    for res in doomed:
        for i in range(len(res) - 1, -1, -1):
            if res[i].name in ("O1", "HO1"):
                del res[i]
    return len(doomed)


def _dihedral(a, b, c, d) -> float:
    b0, b1, b2 = np.subtract(a, b), np.subtract(c, b), np.subtract(d, c)
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def _chair_theta(ring) -> float:
    """Cremer-Pople theta (degrees) of six ring atoms in ring order (O5, C1 ... C5): near 0 or 180 for the two chairs."""
    r = np.asarray(ring, float)
    r = r - r.mean(0)
    j = np.arange(6)
    n = np.cross((r * np.sin(2 * np.pi * j / 6)[:, None]).sum(0), (r * np.cos(2 * np.pi * j / 6)[:, None]).sum(0))
    z = r @ (n / np.linalg.norm(n))
    q3 = (z * (-1.0) ** j).sum() / np.sqrt(6)
    q2 = np.hypot(np.sqrt(2 / 6) * (z * np.cos(4 * np.pi * j / 6)).sum(), np.sqrt(2 / 6) * (z * np.sin(4 * np.pi * j / 6)).sum())
    return float(np.degrees(np.arctan2(q2, q3)))


def ring_signs(plans) -> dict:
    """The chair each residue name has in the fitted models of these sites, as the sign of its C5-O5-C1-C2 torsion (the
    monomer library's ring_1 of a pyranose): {name: +1 or -1}, or 0 where the fitted residues of a name disagree. Only
    rings that are chairs count: a ring the model keeps off its chair (a deposit the floor kept, a sugar distorted in an
    enzyme's site) has a sign that says nothing of the chair, and taken as one it turned the dictionary of its name to the
    other chair (8QOD, 8QQ6, 7QP3, 5DIY in the run covalent-2 before this rule)."""
    signs = collections.defaultdict(set)
    for p in plans:
        for i in p["items"]:
            xyz = {n: x for n, _, x in i["atoms"]}
            ring = ("O5", "C1", "C2", "C3", "C4", "C5")
            if all(k in xyz for k in ring):
                theta = _chair_theta([xyz[k] for k in ring])
                if CHAIR_WITHIN < theta < 180.0 - CHAIR_WITHIN:
                    continue
                signs[i["ccd"]].add(1 if _dihedral(xyz["C5"], xyz["O5"], xyz["C1"], xyz["C2"]) > 0 else -1)
    return {k: (next(iter(v)) if len(v) == 1 else 0) for k, v in signs.items()}


def ring_dictionaries(work: Path, monlib: str, names, esd: float, flipped=(), signs=None) -> list[str]:
    """Copies of the monomer library's dictionaries of these residues with the esd of the ring torsions set to `esd`;
    servalcat takes a dictionary given with --ligand in place of the library's. The residues in `flipped` (C-mannose)
    get the ring torsions of the other chair (1C4: every ring torsion of the library's 4C1 with the opposite sign). With
    `signs` (`ring_signs`), a residue whose fitted chair is the other one than the dictionary's gets the other chair too:
    the library's alpha-D-xylose (XYS) has the torsions of 1C4 (C5-O5-C1-C2 +60, against -60 for XYP, BGC, GLC),
    so held tightly to them, the 4C1 rings of the fits and of the deposits turned to 1C4. A name whose fitted residues
    disagree keeps the library's torsions."""
    out = []
    for name in sorted(set(names)):
        src = Path(monlib) / name[0].lower() / f"{name}.cif"
        if not src.exists():
            continue
        doc = gemmi.cif.read(str(src))
        block = doc.find_block(f"comp_{name}")
        table = block.find("_chem_comp_tor.", ["id", "value_angle", "value_angle_esd"]) if block else None
        rings = [row for row in table if row[0].startswith("ring")] if table else []
        if not rings:
            continue
        ring_1 = next((row for row in rings if row[0] == "ring_1"), None)
        other = signs is not None and ring_1 is not None and signs.get(name, 0) != 0 and \
            (1 if float(ring_1[1]) > 0 else -1) != signs[name]
        for row in rings:
            row[2] = f"{esd:g}"
            if name in flipped or other:
                row[1] = f"{-float(row[1]):g}"
        (work / "dict").mkdir(parents=True, exist_ok=True)
        doc.write_file(str(work / "dict" / f"{name}.cif"))
        out.append(str(work / "dict" / f"{name}.cif"))
    return out


def _dict_sign(monlib: str, name: str) -> int:
    """The sign of the monomer library's ring_1 torsion of a residue (0 when it has none)."""
    src = Path(monlib) / name[0].lower() / f"{name}.cif"
    if not src.exists():
        return 0
    block = gemmi.cif.read(str(src)).find_block(f"comp_{name}")
    table = block.find("_chem_comp_tor.", ["id", "value_angle"]) if block else None
    row = next((r for r in table if r[0] == "ring_1"), None) if table else None
    return 0 if row is None else (1 if float(row[1]) > 0 else -1)


def asn_link_dictionary(work: Path, monlib: str, esd: float) -> str:
    """The monomer library's link pyr-ASN with the esd of its angle CG-ND2-C1 set to `esd`, as a dictionary for
    --ligand (servalcat takes a link given there in place of the library's): <work>/dict/asn_link.cif."""
    src = (Path(monlib) / "list" / "mon_lib_list.cif").read_text()
    i = src.index("data_link_pyr-ASN")
    j = src.index("\ndata_", i + 1)
    block, n = re.subn(r"^(pyr-ASN\s+2\s+CG\s+2\s+ND2\s+1\s+C1\s+\S+\s+)\S+", lambda m: m.group(1) + f"{esd:.2f}", src[i:j], flags=re.M)
    if n != 1:
        raise RuntimeError("no angle CG-ND2-C1 in the library's link pyr-ASN")
    k = src.index("data_link_list")
    head = src[k:src.index("\ndata_", k + 1)].splitlines()
    loop = [l for l in head if l.startswith(("data_link_list", "loop_", "_chem_link."))]
    row = [l for l in head if l.split()[:1] == ["pyr-ASN"]]
    if len(row) != 1:
        raise RuntimeError("no pyr-ASN in the library's link list")
    (work / "dict").mkdir(parents=True, exist_ok=True)
    out = work / "dict" / "asn_link.cif"
    out.write_text("\n".join(loop + row) + "\n\n" + block.rstrip() + "\n")
    return str(out)


def link_outside(link) -> bool | None:
    """Whether a row's link to the protein (`result.link`: bond, angle, and the range the runner checks) is outside its
    range; None when the row has no such record (a Trp site's plane is not checked here)."""
    if not isinstance(link, dict) or link.get("bond") is None or link.get("angle") is None:
        return None
    rng = link.get("range") or (ASN_LINK_RANGE if link.get("anchor", "ASN") == "ASN" else None)
    if not rng or "bond" not in rng or "angle" not in rng:
        return None
    return not (rng["bond"][0] <= link["bond"] <= rng["bond"][1] and rng["angle"][0] <= link["angle"] <= rng["angle"][1])
