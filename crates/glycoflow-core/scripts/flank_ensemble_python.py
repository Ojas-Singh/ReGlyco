#!/usr/bin/env python
"""256 relaxed heavy-atom conformers of a glycan with the Python v9 sampler, with or without the flanking-angle table.

    PYTHONPATH=<GlycoFlow worktree> CUDA_VISIBLE_DEVICES="" python flank_ensemble_python.py \\
        --checkpoint ema_step0150000.pt --library residue_library.json --table flank_table_train.pkl \\
        --sequence DGlcpNAcb1-4DManpb1-4DGlcpNAcb1-4DGlcpNAcb1-OH --n 256 --seed 11 [--plain] --out ens.npz

The path is ``tree_deploy.sample_from_sequence`` (template from the library, ``sample_recorded``, the 300-step relaxation) with the
template flanked first (``flank.flank_template``) unless ``--plain``: "v9 release + flanking-angle table", the sampler of
``tree_generate.py --seq-template --flank``. Writes ``x`` [n, heavy atoms, 3] float32, ``heavy`` (atom indices into the
built structure), ``link_quads`` [T, 4] (the glycosidic torsions phi, psi, omega of the linkages between sugars, as indices into the heavy atoms) and their slot
type. Everything runs on the CPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plain", action="store_true", help="no flanking-angle table")
    p.add_argument("--glycoflow", type=Path, default=Path("/home/ojas/GlycoFlow-runs/v11"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.glycoflow))
    torch.set_num_threads(a.threads)
    from glycoflow.builder import ResidueLibrary
    from glycoflow.flank import flank_template, load_table
    from glycoflow.tree import KIND_TORS
    from glycoflow.tree_deploy import (POLISH_LR, POLISH_STEPS, POLISH_W_REP, load_tree_checkpoint, polish, polish_pairs,
                                       sample_recorded, tree_inputs)

    model, vocab, _ = load_tree_checkpoint(a.checkpoint, "cpu")
    lib = ResidueLibrary.load(a.library)
    inp = tree_inputs(lib, a.sequence, vocab, None, "cpu")
    cond = inp.cond(a.n)
    template = inp.template
    if not a.plain:
        template = flank_template(inp.entry, template, load_table(a.table))
    torch.manual_seed(a.seed)
    x, vals, _ = sample_recorded(model, cond, template.expand(a.n, -1, -1), inp.rank.expand(a.n, -1))
    heavy = torch.as_tensor(inp.heavy)
    local, repel, w, floor = polish_pairs(inp.entry, inp.heavy, "cpu")
    y = polish(x[:, heavy], local, repel, w, floor, POLISH_STEPS, POLISH_LR, POLISH_W_REP)
    # the glycosidic torsions (slot type 1) as indices into the heavy atoms
    bucket = inp.bucket
    tab = {k: v[0].numpy() for k, v in bucket.tree.items()}
    pos = {int(h): i for i, h in enumerate(inp.heavy)}
    quads = np.asarray(inp.entry["torsion_quads"])
    link = []
    R, V = tab["slot_kind"].shape
    for s in range(R):
        if tab["parent"][s] == s:  # the reducing-end sugar: its link is to the aglycone
            continue
        for v in range(V):
            if tab["slot_kind"][s, v] == KIND_TORS and tab["slot_type"][s, v] == 1:
                q = quads[tab["htors"][tab["slot_ref"][s, v]]]
                link.append([pos[int(i)] for i in q] + [s, v])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, x=y.numpy().astype(np.float32), heavy=inp.heavy, link=np.asarray(link, np.int64).reshape(-1, 6),
             sequence=a.sequence, flank=not a.plain, seed=a.seed)
    print(f"{a.out}: {a.n} conformers of {len(inp.heavy)} heavy atoms, {len(link)} glycosidic torsions, flank={not a.plain}")


if __name__ == "__main__":
    main()
