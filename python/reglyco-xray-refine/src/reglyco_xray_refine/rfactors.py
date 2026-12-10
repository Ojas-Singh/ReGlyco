"""R-work and R-free of a model from the deposited amplitudes (gemmi only)."""
from __future__ import annotations

import gemmi
import numpy as np


class Data:
    """The entry's amplitudes and test set; ``score`` gives R-work and R-free of a model.

    Fc from the atoms, a flat bulk solvent from the model's mask (refmac radii) and an overall anisotropic scale;
    scale and solvent are fitted on the work reflections and applied to all. Intensities: F = sqrt(I) for I > 0.
    """

    def __init__(self, mtz_path, labin, test=None, d_high=None):
        mtz = gemmi.read_mtz_file(str(mtz_path))
        mtz.ensure_asu()  # the calculated amplitudes come in gemmi's asymmetric unit; deposited indices need not
        self.cell, self.sg = mtz.cell, mtz.spacegroup
        labels = labin.split(",")
        col = lambda l: np.array(mtz.column_with_label(l), dtype=np.float64)
        if labels[0].upper().startswith("I"):
            i, si = col(labels[0]), col(labels[1])
            with np.errstate(invalid="ignore", divide="ignore"):
                fo = np.sqrt(np.where(i > 0, i, np.nan))
                sig = si / (2 * fo)
        else:
            fo, sig = col(labels[0]), col(labels[1])
        flag = col(labels[2]) if len(labels) > 2 and test is not None else np.zeros(len(fo))
        ok = np.isfinite(fo) & np.isfinite(sig) & np.isfinite(flag) & (fo > 0)
        # deposited data sometimes list systematically absent reflections; a model has no amplitude for them
        ok &= ~self.sg.operations().systematic_absences(mtz.make_miller_array())
        d = mtz.make_d_array()
        if d_high:
            ok &= ~(d < d_high - 5e-3)
        self.hkl = mtz.make_miller_array()[ok]
        self.fo, self.sig, self.d = fo[ok], sig[ok], d[ok]
        self.test = (flag[ok] == test) if test is not None else np.zeros(int(ok.sum()), dtype=bool)
        self.d_min = float(self.d.min()) * 0.9999  # float32 d-spacings: keep the edge reflection
        self.index = {tuple(h): i for i, h in enumerate(self.hkl.tolist())}

    def _observations(self, keep):
        m = gemmi.Mtz(with_base=False)
        m.spacegroup = self.sg
        m.set_cell_for_all(self.cell)
        m.add_dataset("x")
        for label, kind in (("H", "H"), ("K", "H"), ("L", "H"), ("F", "F"), ("SIGF", "Q")):
            m.add_column(label, kind)
        m.set_data(np.column_stack([self.hkl[keep], self.fo[keep], self.sig[keep]]).astype(np.float32))
        return m.get_value_sigma("F", "SIGF")

    def score(self, st: gemmi.Structure) -> dict:
        st.cell, st.spacegroup_hm = self.cell, self.sg.hm
        model = st[0]
        dc = gemmi.DensityCalculatorX()
        dc.d_min = self.d_min
        dc.grid.setup_from(st)
        dc.set_refmac_compatible_blur(model)
        dc.put_model_density_on_grid(model)
        fc = gemmi.transform_map_to_f_phi(dc.grid).prepare_asu_data(dmin=self.d_min, unblur=dc.blur)
        mask = gemmi.FloatGrid()
        mask.setup_from(st, spacing=min(0.6, self.d_min / 2 - 1e-9))
        gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac).put_mask_on_float_grid(mask, model)
        fm = gemmi.transform_map_to_f_phi(mask).prepare_asu_data(dmin=self.d_min)
        work = ~self.test
        sc = gemmi.Scaling(self.cell, self.sg)
        sc.use_solvent = True
        sc.prepare_points(fc, self._observations(work), fm)
        sc.fit_isotropic_b_approximately()
        sc.fit_parameters()
        sc.scale_data(fc, fm)
        calc = np.full(len(self.fo), np.nan)
        for h, v in zip(fc.miller_array.tolist(), np.abs(fc.value_array)):
            i = self.index.get(tuple(h))
            if i is not None:
                calc[i] = v
        if not np.isfinite(calc).all():
            raise RuntimeError("reflections without a calculated amplitude")
        r = lambda m: float(np.abs(self.fo[m] - calc[m]).sum() / self.fo[m].sum()) if m.any() else None
        return {"r_work": r(work), "r_free": r(self.test), "n_work": int(work.sum()), "n_free": int(self.test.sum())}
