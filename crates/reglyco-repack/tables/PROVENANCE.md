# Where these tables come from

They are exported from the GlycoRepack pipeline (https://github.com/Ojas-Singh/GlycoRepack,
tag `v1.0.0`) by `export/export_stage1.py`, and are the constants of its frozen
"Mode A": nothing here was fitted in this repository.

| file | what it is |
|---|---|
| `asn_glcnac_geometry.json` | Bond lengths, angles and the rigid GlcNAc chair of a glycosylated asparagine (medians of the PDB-wide refit), and the candidate grid. |
| `sidechain_topology.json` | The amino acids and the side-chain atoms the terms are computed on. |
| `stage1_scorer.json` | The sixteen terms' means, standard deviations and weights (fitted on training clusters), and the selection constants. |
| `stage1_prior.json` | 6,000 training sites, cluster-balanced: χ1, χ2 and glycosidic φ of the refitted glycan and the backbone φ, ψ of its asparagine. The kernel estimates of the two prior terms are made from these rows. |
| `rerank.json` | The four weights of the final choice among relaxed candidates (fitted on 148 development sites). |

The export checks itself: it recomputes the pipeline's stored features with the
same code and reference and stops if they differ.

`tests/fixtures/` holds what the pipeline computed for twelve sites of its open
benchmark sets and its final choice at all 157 sites of the deposited-backbone
set; `tests/parity.rs` holds this crate to them. No site of the pipeline's
locked post-2024 set is in this repository.
