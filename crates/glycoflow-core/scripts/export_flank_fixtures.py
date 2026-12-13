#!/usr/bin/env python
"""Parity fixtures for the flanking-angle table of the Rust tree engine (`glycoflow_core::tree::flank`).

This is the v9 version (GlycoFlow worktree with the old module names). For GlycoFlow-Tree v13 (table format 2, bridge means) use
`scripts/tree/export_rust_flank.py` of the GlycoFlow `v13-rust` branch, which writes the same files plus `template_bridge`.

    PYTHONPATH=<GlycoFlow worktree> CUDA_VISIBLE_DEVICES="" python export_flank_fixtures.py \\
        --checkpoint models/v9_release/ema_step0150000.pt --library model/residue_library.json \\
        --table glycoflow/resources/flank_table_train.pkl --out model/flank_fixtures [--glycoflow <worktree>]

Writes ``<out>/<case>.safetensors`` for every case of ``CASES`` plus ``flank_table.json`` (the table as the engine reads
it, ``export_flank_table.py``) and ``flank_table_no_f.json`` (the same without level f, which leaves the linkage of the case
``gnac16_nof`` without a usable context). Per case:

  template_plain, template_flank (f32), template_flank_f64   the rigid template before and after ``flank.flank_template``
  link_*                                                      per linkage: sugar, level (0..5 = d c b a e f, -1 none),
                                                              training glycans, chain atoms, parent / child residue id
  meta ``links``                                              the same with the context texts of the six levels
  template_values                                             ``tree.slot_values`` of the flanked template
  rp_*                                                        three conformers sampled with the flanked template as the
                                                              rigid template, with every draw and mixture parameter
                                                              (``tree_deploy.sample_recorded``); the Rust test replays the
                                                              draws and compares parameters and coordinates

The model is the v9 release checkpoint (``--checkpoint``), the sampler is the one of ``tree_generate.py --seq-template
--flank``: the template is flanked, every slot value of the template is kept, the rest of the sampler is unchanged.
Everything runs on the CPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_flank_table import LEVELS, export, key_text  # noqa: E402

CASES = {
    "lacnac": "DGalpb1-4DGlcpNAcb1-OH",  # a disaccharide
    "single": "DGlcpNAcb1-OH",  # no linkage: the table changes nothing
    "core_man3": "DManpa1-6[DManpa1-3]DManpb1-4DGlcpNAcb1-4DGlcpNAcb1-OH",  # N-glycan core, a 1-6 linkage
    "man5": "DManpa1-3[DManpa1-6]DManpa1-6[DManpa1-3]DManpb1-4DGlcpNAcb1-4DGlcpNAcb1-OH",  # high mannose
    "man8": "DManpa1-2DManpa1-6[DManpa1-3]DManpa1-6[DManpa1-2DManpa1-2DManpa1-3]DManpb1-4DGlcpNAcb1-4DGlcpNAcb1-OH",
    "bisect_fuc": "DGalpb1-4DGlcpNAcb1-2DManpa1-3[DGlcpNAcb1-4][DGalpb1-4DGlcpNAcb1-2DManpa1-6]DManpb1-4DGlcpNAcb1-4[LFucpa1-6]"
                  "DGlcpNAcb1-OH",  # biantennary, bisecting GlcNAc, core fucose
    "sialyl_biantennary": "DNeup5Aca2-6DGalpb1-4DGlcpNAcb1-2DManpa1-6[DNeup5Aca2-3DGalpb1-4DGlcpNAcb1-2DManpa1-3]"
                          "DManpb1-4DGlcpNAcb1-4[LFucpa1-6]DGlcpNAcb1-OH",  # 12 sugars, sialic acids, core fucose
    "sialyl_t": "DNeup5Aca2-3DGalpb1-3DGalpNAca1-OH",  # an O-glycan
    "core2": "DGalpb1-3[DGlcpNAcb1-6]DGalpNAca1-OH",  # an O-glycan, core 2
    "gag_cs": "DGlcpAb1-3DGalpNAc[4S]b1-4DGlcpAb1-3DGalpNAc[4S]b1-OH",  # chondroitin-4-sulfate tetrasaccharide
    "gag_hep": "LIdopA[2S]a1-4DGlcpNS[6S]a1-4LIdopA[2S]a1-4DGlcpNS[6S]a1-OH",  # sulfated heparin tetrasaccharide
    "polysia8": "DNeup5Aca2-8DNeup5Aca2-8DNeup5Aca2-OH",  # 2-8 linkages: two chain angles
    "polysia9": "DNeup5Aca2-9DNeup5Aca2-9DNeup5Aca2-OH",  # 2-9 linkages: three chain angles
    "araf4": "LArafa1-3LArafb1-2LArafb1-2LArafb1-OH",  # furanoses
    "galf": "DGalfb1-6DManpa1-2DManpa1-OH",  # a furanose; back-off to b and f
    "level_e": "DManpa1-4DManpa1-2DManpa1-OH",  # back-off to level e
    "level_a": "DManpa1-4DGalpa1-2DManpa1-OH",  # back-off to level a
    "mixed_levels": "DXylpa1-2[DManpa1-6DManpa1-6DManpa1-3]DManpa1-OH",  # levels a, b, d and f in one glycan
    "gnac16": "DGalpNAca1-6DGalpNAca1-OH",  # its context is found at level f only
    "gnac16_nof": "DGalpNAca1-6DGalpNAca1-OH",  # the same with a table without level f: no usable context
    "sulfated": "DGalp[6S]b1-4DGlcp[6S]b1-OH",
    "sulfated_3s": "DGalp[3S]b1-4DGlcpNAcb1-OH",
    "gal16": "DGalpb1-6DGlcpNAcb1-OH",
}
N_REPLAY = 3


def np_(t):
    return t.detach().cpu().numpy()


def export_case(name, seq, model, vocab, lib, table, table_name, out_dir, save_safetensors):
    from glycoflow.flank import _LV, _NoVocab, flank_plan, linkage_records
    from glycoflow.tree import slot_values, tree_tables
    from glycoflow.tree_deploy import sample_recorded, tree_inputs

    inp = tree_inputs(lib, seq, vocab, None, "cpu")
    entry, template = inp.entry, inp.template  # template: the rigid template, float32 [N,3]
    plan = flank_plan(entry, table)
    x64 = template.double()[None]
    y64 = plan.apply(x64)[0]
    from glycoflow.flank import flank_template

    y32 = flank_template(entry, template, table)
    assert y32.dtype == torch.float32 and y32.shape == template.shape
    t = tree_tables(entry, _NoVocab(), seed=0)
    rid = np.asarray(entry["res_ids"])
    recs = linkage_records(entry, table["code_table"])
    links, rows = [], []
    for L in plan.links:
        cx, o, c1 = (int(v) for v in t["ang_tri"][L["sugar"]])
        rec = recs[(int(rid[o]), int(rid[c1]))]
        from glycoflow.flank import _lkey

        keys = [key_text(_lkey(rec, _LV[lv])) for lv in LEVELS]
        lv = -1 if L["level"] is None else LEVELS.index(L["level"])
        n_glycans = -1 if L["entry"] is None else int(L["entry"]["n_glycans"])
        rows.append((L["sugar"], lv, n_glycans, len(L["chain"]), int(rid[o]), int(rid[c1])))
        links.append({"sugar": int(L["sugar"]), "level": L["level"], "n_glycans": n_glycans if n_glycans >= 0 else None,
                      "n_chain": len(L["chain"]), "parent_res": int(rid[o]), "child_res": int(rid[c1]), "keys": keys,
                      "angles": None if L["entry"] is None else [float(v) for v in L["entry"]["mean"]]})
    arr = np.asarray(rows, np.int64).reshape(-1, 6)
    arrays = {"template_plain": np_(template), "template_flank": np_(y32), "template_flank_f64": np_(y64).astype(np.float64),
              "link_sugar": arr[:, 0], "link_level": arr[:, 1], "link_n_glycans": arr[:, 2], "link_nchain": arr[:, 3],
              "link_parent_res": arr[:, 4], "link_child_res": arr[:, 5]}
    cond1 = inp.cond(1)
    tpl = y32  # the flanked template is the sampler's rigid template
    arrays["template_values"] = np_(slot_values(cond1, tpl[None])[0])
    S = N_REPLAY
    cond = inp.cond(S)
    torch.manual_seed(1000 + sum(map(ord, name)))
    x, vals, log = sample_recorded(model, cond, tpl.expand(S, -1, -1), inp.rank.expand(S, -1), record=True)
    R, V = cond["slot_kind"].shape[1:]
    M = model.cfg.mixtures
    pc = np.zeros((S, R, V, 4 * M), np.float32)
    pr = np.zeros((S, R, V, 3 * M), np.float32)
    val = np.zeros((S, R, V), np.float32)
    for e in log:
        s, v = e["sugar"], e["slot"]
        pc[:, s, v], pr[:, s, v], val[:, s, v] = np_(e["pc"]), np_(e["pr"]), np_(e["value"])
    arrays.update({"rp_pc": pc, "rp_pr": pr, "rp_value": val, "rp_vals": np_(vals), "rp_x": np_(x), "rp_rank": np_(inp.rank)})
    meta = {"name": name, "sequence": seq, "table_file": table_name, "n_atoms": len(entry["atom_names"]), "n_sugars": R,
            "n_slots": V, "links": json.dumps(links)}
    save_safetensors(out_dir / f"{name}.safetensors", arrays, meta)
    lv = "".join(("-" if l["level"] is None else l["level"]) for l in links) or "(no linkage)"
    d = float(np.abs(np_(y32) - np_(template)).max())
    print(f"{name:20s} {len(entry['atom_names']):4d} atoms {R:2d} sugars {len(links):2d} linkages, levels {lv:14s} "
          f"max template change {d:.3f} A", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True, help="flank_table_train.pkl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--glycoflow", type=Path, default=Path("/home/ojas/GlycoFlow-runs/v11"),
                   help="the GlycoFlow worktree with glycoflow/flank.py and scripts/export_tree_rust.py")
    p.add_argument("--cases", nargs="*", default=list(CASES))
    a = p.parse_args()
    sys.path.insert(0, str(a.glycoflow))
    sys.path.insert(0, str(a.glycoflow / "scripts"))
    torch.set_num_threads(4)
    from export_tree_rust import save_safetensors
    from glycoflow.builder import ResidueLibrary
    from glycoflow.flank import load_table
    from glycoflow.tree_deploy import load_tree_checkpoint

    a.out.mkdir(parents=True, exist_ok=True)
    export(a.table, a.out / "flank_table.json")
    table = load_table(a.table)
    # the same table without level f
    reduced = copy.deepcopy(table)
    reduced["table"]["f"] = {}
    tmp = a.out / "_reduced.pkl"
    tmp.write_bytes(pickle.dumps(reduced))
    export(tmp, a.out / "flank_table_no_f.json")
    tmp.unlink()
    model, vocab, _ = load_tree_checkpoint(a.checkpoint, "cpu")
    lib = ResidueLibrary.load(a.library)
    for name in a.cases:
        use = reduced if name.endswith("_nof") else table
        export_case(name, CASES[name], model, vocab, lib, use, "flank_table_no_f.json" if use is reduced else "flank_table.json",
                    a.out, save_safetensors)


if __name__ == "__main__":
    main()
