#!/usr/bin/env python3
"""compare_runner_outputs.py BASE_DIR NEW_DIR [tol]: compare the results.jsonl (and glycan PDBs) of two runs of the
batch runner (examples/pdbwide2.rs), e.g. two builds on the same inputs. Ignores timings, `engine` and `recipe_version`.
Floats within tol (abs or rel) are equal; prints each site as identical or lists its differences."""
import json, sys, os, math, glob

tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
IGNORE = {"engine", "seconds", "fit_seconds", "recipe_version", "preparation_seconds", "prior_seconds", "elapsed", "time"}

def rows(d):
    out = {}
    for f in glob.glob(os.path.join(d, "results*.jsonl")) + glob.glob(os.path.join(d, "final*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            out[r["name"]] = r
    return out

diffs = []
def walk(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            # a key that is null on one side and absent on the other is the same record
            if k not in a:
                if b[k] is not None: diffs.append((path + "/" + k, "missing in base", b[k]))
                continue
            if k not in b:
                if a[k] is not None: diffs.append((path + "/" + k, a[k], "missing in new"))
                continue
            walk(a[k], b[k], path + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((path, f"len {len(a)}", f"len {len(b)}")); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not (abs(a - b) <= tol * max(1.0, abs(a), abs(b)) or (math.isnan(a) and math.isnan(b))):
            diffs.append((path, a, b))
    else:
        if a != b:
            diffs.append((path, a, b))

A, B = rows(sys.argv[1]), rows(sys.argv[2])
names = sorted(set(A) | set(B))
bad = 0
for n in names:
    diffs.clear()
    if n not in A or n not in B:
        print(f"{n}: only in {'base' if n in A else 'new'}"); bad += 1; continue
    a, b = A[n], B[n]
    if a.get("status") != b.get("status"):
        print(f"{n}: status {a.get('status')} vs {b.get('status')} {a.get('error')} {b.get('error')}"); bad += 1; continue
    if a.get("status") != "ok":
        print(f"{n}: both {a.get('status')}: {a.get('error')} | {b.get('error')}"); continue
    walk(a["result"], b["result"], "")
    # pdb coordinates
    entry = a["entry"]
    for suffix in (".pdb", ".final.pdb"):
        pa, pb = os.path.join(sys.argv[1], entry, n + suffix), os.path.join(sys.argv[2], entry, n + suffix)
        if os.path.exists(pa) and os.path.exists(pb):
            la = [l for l in open(pa) if l.startswith("HETATM")]
            lb = [l for l in open(pb) if l.startswith("HETATM")]
            if len(la) != len(lb):
                diffs.append((suffix, f"{len(la)} atoms", f"{len(lb)} atoms"))
            else:
                m = 0.0
                for x, y in zip(la, lb):
                    m = max(m, max(abs(float(x[30 + 8*k:38 + 8*k]) - float(y[30 + 8*k:38 + 8*k])) for k in range(3)))
                if m > 0.002: diffs.append((suffix, "max coordinate diff", m))
    if diffs:
        bad += 1
        print(f"{n}: {len(diffs)} differences")
        for d in diffs[:12]: print("   ", d)
    else:
        print(f"{n}: identical (tol {tol})")
print(f"{len(names)} sites, {bad} with differences")
