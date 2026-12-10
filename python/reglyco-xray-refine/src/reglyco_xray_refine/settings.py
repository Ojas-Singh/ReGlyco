"""The settings of the refinement stage. The defaults are the recipe of the PDB-wide database (see docs/xray-refine.md)."""
from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass, field


@dataclass
class Settings:
    servalcat: str = field(default_factory=lambda: os.environ.get("REGLYCO_SERVALCAT") or shutil.which("servalcat") or "servalcat")
    monlib: str = field(default_factory=lambda: os.environ.get("REGLYCO_MONLIB", ""))  # CCP4 monomer library, the `monomers` folder
    # entries at a lower resolution than this (A) are not refined (their glycans get B-factors only, see b_only)
    limit: float = 3.0
    cycles: int = 20
    # the fit is kept unless its mean local correlation is lower than the deposit's by more than this
    margin: float = 0.01
    # esd (degrees) of the ring torsions of the sugars in the run; 0: the monomer library's value
    ring_esd: float = 1.0
    ring_from: float = 0.0  # entries from this resolution (A) on
    # a cis N-acetyl, a distorted ring or a cis link of the deposit that the fit mended counts as a change of chemistry
    mended_is_change: bool = True
    # esd (degrees) of the angle CG-ND2-C1 of the link pyr-ASN; 0: the library's value
    asn_link_esd: float = 0.5
    # anisotropic ADPs in the run when more than aniso_share of the deposit's atoms carry them, and the resolution
    # beyond which they stay as deposited (coordinates only)
    aniso_share: float = 0.4
    aniso_limit: float = 2.5
    adp: str | None = None  # iso, aniso or fix for every entry (experiments)
    # a refined model whose link to the protein is outside the range the runner checks while its first pass is within,
    # or whose covalent geometry is stretched (bond rmsd > geom_bond A or 1-3 rmsd > geom_13 A): the first pass stays
    link_revert: bool = True
    geom_bond: float = 0.03
    geom_13: float = 0.10
    # B-factors of the glycans of entries beyond `limit`: a B-only refinement (coordinates fixed), `b_cycles` cycles
    b_only: bool = True
    b_cycles: int = 10
    # a glycan whose atoms all carry the default B of 30 (no refinement gave it B-factors) takes its anchor residue's B
    anchor_b: bool = True

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("servalcat")
        d.pop("monlib")
        return d
