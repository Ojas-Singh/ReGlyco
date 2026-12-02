#!/usr/bin/env python
"""Compare ensembles of one glycan: glycosidic torsion marginals and radius of gyration.

    python flank_ensemble_compare.py --py-flank-a a.npz --py-flank-b b.npz --py-plain p.npz \\
        --rust-flank r.f32 [--rust-plain rp.f32]

``*.npz`` are written by ``flank_ensemble_python.py`` (heavy-atom coordinates of the relaxed conformers and the glycosidic torsions
as indices into the heavy atoms); ``*.f32`` are the raw heavy-atom coordinates of ``examples/tree_sample.rs --raw`` (little-endian float32,
conformer after conformer, atoms in the order of the built structure). Prints, per glycosidic torsion, the circular
Wasserstein-1 distance (degrees) between pairs of ensembles, and the radius of gyration (mean, sd, Wasserstein-1, Angstrom). The distance of two
independent Python ensembles of the same model is the sampling noise floor.
"""
import argparse

import numpy as np


def dihedral(x, q):
    p0, p1, p2, p3 = (x[:, q[k]] for k in range(4))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1)))


def circ_w1(a, b, bins=720):
    """Circular Wasserstein-1 (degrees) of two samples of angles: the minimum over a shift of the integrated |CDF difference|."""
    edges = np.linspace(-180, 180, bins + 1)
    ca = np.cumsum(np.histogram(a, edges)[0]) / len(a)
    cb = np.cumsum(np.histogram(b, edges)[0]) / len(b)
    d = ca - cb
    return float(np.abs(d - np.median(d)).sum() * (360.0 / bins))


def lin_w1(a, b):
    n = min(len(a), len(b))
    q = (np.arange(n) + 0.5) / n
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())


def rg(x):
    c = x - x.mean(1, keepdims=True)
    return np.sqrt((c ** 2).sum(-1).mean(-1))


def angle_means(x, pairs, triples):
    """Ensemble mean (degrees) of every bonded heavy-atom angle a-b-c."""
    a, b, c = (x[:, triples[:, k]] for k in range(3))
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1))).mean(0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("py-flank-a", "py-flank-b", "py-plain", "rust-flank", "rust-plain"):
        p.add_argument(f"--{k}", required=k in ("py-flank-a", "py-flank-b", "py-plain", "rust-flank"))
    a = p.parse_args()
    ref = np.load(a.py_flank_a)
    link, n_heavy = ref["link"], len(ref["heavy"])
    sets = {"py_flank_a": ref["x"], "py_flank_b": np.load(a.py_flank_b)["x"], "py_plain": np.load(a.py_plain)["x"],
            "rust_flank": np.fromfile(a.rust_flank, "<f4").reshape(-1, n_heavy, 3)}
    if a.rust_plain:
        sets["rust_plain"] = np.fromfile(a.rust_plain, "<f4").reshape(-1, n_heavy, 3)
    print(f"{str(ref['sequence'])[:100]}  ({n_heavy} heavy atoms, {len(link)} glycosidic torsions)")
    tors = {k: np.stack([dihedral(x.astype(np.float64), q[:4]) for q in link], 1) for k, x in sets.items()}
    pairs = [("rust_flank", "py_flank_a"), ("rust_flank", "py_flank_b"), ("py_flank_a", "py_flank_b"), ("py_plain", "py_flank_a")]
    if a.rust_plain:
        pairs += [("rust_plain", "py_plain"), ("rust_plain", "rust_flank")]
    print(f"{'circular W1 of the glycosidic torsions (deg)':46s} {'mean':>6s} {'max':>6s}   per torsion")
    for u, v in pairs:
        w = [circ_w1(tors[u][:, t], tors[v][:, t]) for t in range(len(link))]
        print(f"  {u + ' vs ' + v:44s} {np.mean(w):6.2f} {np.max(w):6.2f}   " + " ".join(f"{x:5.2f}" for x in w))
    # bonded heavy-atom angles (bonds: heavy pairs closer than 1.9 A in the first conformer): the ensemble mean of each; the table
    # changes the angles that flank the glycosidic bridges only
    d0 = np.linalg.norm(sets["py_flank_a"][0][:, None] - sets["py_flank_a"][0][None], axis=-1)
    bonded = np.argwhere(np.triu((d0 < 1.9) & (d0 > 0.1), 1))
    nb = [[] for _ in range(n_heavy)]
    for i, j in bonded:
        nb[i].append(j)
        nb[j].append(i)
    triples = np.asarray([(x, m, y) for m in range(n_heavy) for x in nb[m] for y in nb[m] if x < y])
    mean = {k: angle_means(x.astype(np.float64), bonded, triples) for k, x in sets.items()}
    print(f"{'ensemble-mean bonded angles, |difference| (deg)':46s} {'rms':>6s} {'max':>6s} {'n > 1 deg':>10s}   ({len(triples)} angles)")
    for u, v in pairs:
        d = np.abs(mean[u] - mean[v])
        print(f"  {u + ' vs ' + v:44s} {np.sqrt((d ** 2).mean()):6.2f} {d.max():6.2f} {int((d > 1).sum()):10d}")
    print(f"{'radius of gyration (A)':46s} {'mean':>6s} {'sd':>6s} {'W1 vs py_flank_a':>17s}")
    r = {k: rg(x.astype(np.float64)) for k, x in sets.items()}
    for k in sets:
        print(f"  {k:44s} {r[k].mean():6.3f} {r[k].std():6.3f} {lin_w1(r[k], r['py_flank_a']):17.3f}")


if __name__ == "__main__":
    main()
