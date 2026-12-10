"""The reflection data of an entry: PDB structure-factor files (mmCIF) or an MTZ file -> an MTZ file servalcat reads, the
column labels, and the deposit's test-set flag as servalcat reads it."""
from __future__ import annotations

import gzip
import re
import subprocess
from pathlib import Path

import gemmi
import numpy as np


def _merge_anomalous(mtz: gemmi.Mtz, kind: str) -> gemmi.Mtz:
    """I(+)/I(-) or F(+)/F(-) only -> their mean (plain average of the measured mates, sigma propagated)."""
    lab = {"I": ("I(+)", "SIGI(+)", "I(-)", "SIGI(-)"), "F": ("F(+)", "SIGF(+)", "F(-)", "SIGF(-)")}[kind]
    a = np.array(mtz, copy=False)
    col = {c.label: i for i, c in enumerate(mtz.columns)}
    p, sp, m, sm = (a[:, col[x]] for x in lab)
    hp, hm = ~np.isnan(p), ~np.isnan(m)
    both = hp & hm
    v = np.where(both, 0.5 * (p + m), np.where(hp, p, m))
    s = np.where(both, 0.5 * np.sqrt(sp ** 2 + sm ** 2), np.where(hp, sp, sm))
    out = gemmi.Mtz(with_base=True)
    out.spacegroup, out.cell = mtz.spacegroup, mtz.cell
    out.add_dataset("merged")
    names = [("IMEAN", "J"), ("SIGIMEAN", "Q")] if kind == "I" else [("FP", "F"), ("SIGFP", "Q")]
    free = "FreeR_flag" in col
    if free:
        out.add_column("FreeR_flag", "I")
    for n, t in names:
        out.add_column(n, t)
    keep = hp | hm
    cols = [a[:, :3]] + ([a[:, col["FreeR_flag"], None]] if free else []) + [v[:, None], s[:, None]]
    out.set_data(np.hstack(cols)[keep])
    return out


def _convert(sf_path: Path, mtz_path: Path) -> str:
    """Structure factors (first block with amplitudes or intensities) -> MTZ; returns the labin."""
    for rb in gemmi.as_refln_blocks(gemmi.cif.read(str(sf_path))):
        mtz = gemmi.CifToMtz().convert_block_to_mtz(rb)
        labels = [c.label for c in mtz.columns]
        for kind in ("F", "I"):
            if f"{kind}(+)" in labels and not ({"FP", "I", "IMEAN"} & set(labels)):
                mtz = _merge_anomalous(mtz, kind)
                labels = [c.label for c in mtz.columns]
                break
        free = "FreeR_flag" if "FreeR_flag" in labels else None
        for f, s in (("FP", "SIGFP"), ("I", "SIGI"), ("IMEAN", "SIGIMEAN")):
            if f in labels and s in labels:
                mtz.write_to_file(str(mtz_path))
                return ",".join([f, s] + ([free] if free else []))
    raise ValueError("no amplitudes or intensities in the structure-factor file")


def _sf_to_mtz(sf_path: Path, mtz_path: Path, work: Path) -> tuple[str, list[str]]:
    """`_convert`, and two kinds of deposit it does not read: a file with a tag given twice in its `_audit` category (read
    without that category), and amplitudes without a sigma column (the 1980s and 1990s; given a SIGFP of zero, which
    `fill_missing_sigmas` then sets). Returns the labin and what was done."""
    notes = []
    try:
        gemmi.cif.read(str(sf_path))
    except (RuntimeError, ValueError) as ex:
        if "duplicate tag _audit." not in str(ex):
            raise
        kept, audit = [], False
        opener = gzip.open if str(sf_path).endswith(".gz") else open
        with opener(sf_path, "rt", errors="replace") as fh:
            for x in fh:
                if x.startswith("_audit."):
                    audit = True
                elif audit and x.startswith(("_", "loop_", "data_")):
                    audit = False
                if not audit:
                    kept.append(x)
        sf_path = work / "sf_read.cif"
        sf_path.write_text("".join(kept))
        notes.append("structure-factor file read without its _audit category (a tag given twice)")
    try:
        return _convert(sf_path, mtz_path), notes
    except ValueError as ex:
        if "no amplitudes or intensities" not in str(ex):
            raise
        for rb in gemmi.as_refln_blocks(gemmi.cif.read(str(sf_path))):
            mtz = gemmi.CifToMtz().convert_block_to_mtz(rb)
            labels = [c.label for c in mtz.columns]
            if "FP" in labels and "SIGFP" not in labels:
                data = np.array(mtz, copy=True)
                mtz.add_column("SIGFP", "Q", dataset_id=mtz.columns[labels.index("FP")].dataset_id, pos=labels.index("FP") + 1, expand_data=False)
                mtz.set_data(np.insert(data, labels.index("FP") + 1, 0.0, axis=1))
                mtz.write_to_file(str(mtz_path))
                return ",".join(["FP", "SIGFP"] + (["FreeR_flag"] if "FreeR_flag" in labels else [])), notes
        raise


def fill_missing_sigmas(mtz_path: Path, labin: str) -> bool:
    """Amplitudes deposited without measurement errors (every SIGFP zero) leave servalcat no data: each gets a sigma of 1%
    of its amplitude."""
    f, sig = labin.split(",")[:2]
    if f != "FP":
        return False
    mtz = gemmi.read_mtz_file(str(mtz_path))
    data = np.array(mtz, copy=True)
    labels = [c.label for c in mtz.columns]
    amp, s = data[:, labels.index(f)], data[:, labels.index(sig)]
    if np.any(s[np.isfinite(s)] > 0):
        return False
    data[:, labels.index(sig)] = np.maximum(0.01 * np.abs(amp), 1e-6 * np.nanmean(np.abs(amp)))
    mtz.set_data(data)
    mtz.write_to_file(str(mtz_path))
    return True


def test_flag(servalcat: str, mtz: Path, labin: str, model: Path, work: Path, timeout: int = 1800) -> dict | None:
    """The test set as servalcat reads the flag column, from a sigmaA run on the whole deposit with the test reflections
    left out of the estimate; None when the flags cannot be used."""
    r = subprocess.run([servalcat, "sigmaa", "--hklin", str(mtz), "--labin", labin, "--model", str(model), "-s", "xray",
                        "--use", "work", "-o", "full"], capture_output=True, text=True, cwd=work, timeout=timeout)
    log = work / "full.log"
    if r.returncode != 0 or not log.exists():
        return None
    text = log.read_text()
    guess = re.search(r"best guess: free = (-?\d+)", text)
    rv = re.search(r"R1?work = ([\d.]+) R1?free = ([\d.]+)", text)
    if not guess:
        return None
    return {"free_flag": int(guess.group(1)), "servalcat_r_work": float(rv.group(1)) if rv else None,
            "servalcat_r_free": float(rv.group(2)) if rv else None}


def prepare(sf: Path, deposit: Path, work: Path, servalcat: str) -> dict:
    """The data of an entry for the refinement: {sf (MTZ), sf_labin, free_flag, notes}. `sf` is the PDB's structure-factor
    mmCIF (`<ID>-sf.cif[.gz]`) or an MTZ file with amplitudes or intensities and, optionally, a FreeR_flag column."""
    sf, deposit, work = Path(sf).resolve(), Path(deposit).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out = {"notes": []}
    mtz = work / "data.mtz"
    if str(sf).endswith((".mtz",)):
        m = gemmi.read_mtz_file(str(sf))
        labels = [c.label for c in m.columns]
        for f, s in (("FP", "SIGFP"), ("F", "SIGF"), ("I", "SIGI"), ("IMEAN", "SIGIMEAN")):
            if f in labels and s in labels:
                labin = ",".join([f, s] + (["FreeR_flag"] if "FreeR_flag" in labels else []))
                break
        else:
            raise ValueError("no amplitude/sigma or intensity/sigma columns in the MTZ file (FP/SIGFP, F/SIGF, I/SIGI, IMEAN/SIGIMEAN)")
        m.write_to_file(str(mtz))
    else:
        labin, notes = _sf_to_mtz(Path(sf), mtz, work)
        out["notes"] += notes
    if fill_missing_sigmas(mtz, labin):
        out["notes"].append("no sigmas in the deposit: 1% of each amplitude")
    out.update(sf=str(mtz), sf_labin=labin, free_flag=None)
    if labin.count(",") == 2:
        full = work / "full.cif"
        st = gemmi.read_structure(str(deposit))
        st.setup_entities()
        st.make_mmcif_document().write_file(str(full))
        test = test_flag(servalcat, mtz, labin, full, work)
        full.unlink(missing_ok=True)
        if test:
            out.update(test)
    return out
