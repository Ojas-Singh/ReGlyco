"""Version strings. `VERSION` is the package; `RECIPE` names the refinement rules the PDB-wide database was made with."""
VERSION = "1.0.0"
# v2.2 = the stage of the published database (ring esd 1 deg, mended deposit errors count as a change), "+asn-link" = the
# esd of the pyr-ASN angle and the revert of a link or geometry the refinement spoiled (database rounds 1 and 2),
# "+b" = glycan B-factors beyond the resolution limit (round 3)
RECIPE = "xray-v2.2+asn-link+b"
SERVALCAT = "0.4.142"
MONLIB_COMMIT = "0af022bf6f7c401d59c7bf106e6709fc5f57c3d4"


def citation() -> str:
    return f"reglyco-xray-refine {VERSION} (recipe {RECIPE}; servalcat {SERVALCAT}, CCP4 monomer library {MONLIB_COMMIT[:8]})"
