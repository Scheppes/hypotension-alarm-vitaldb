# reports/

Working records from the build, kept as they were written.

The `phaseN_report.md` files are the per-phase engineering logs and are **in Chinese**; they are the internal record of what was claimed, what was measured and what had to be fixed at each step. The English narrative a reader wants is in two places: the top-level `README.md`, and `WRITTEN_DESCRIPTION.md`, which is the text submitted to the hackathon.

The machine-readable side is language-neutral:

| File | What it is |
|---|---|
| `phaseN_checks.json` | the acceptance checks for phase N: which values were re-derived, from which frozen file, and whether they matched |
| `phase5b_repro/` | one full rerun of `run_all.py` in a fresh clone: per-step return codes and wall times, plus the regenerated fingerprint and held-out record |
| `phase5b_repro/run_all_summary.json` | the summary of that rerun (18 steps, all return codes 0) |
| `fix_two_cases.json` | the two cases that needed a second download and what changed |

Nothing in this folder is a secondary source of truth. Every number quoted in the Chinese logs is re-derived from `results/` and `data/` by the scripts named in each log, and the English text in `WRITTEN_DESCRIPTION.md` is generated from those same files by `src/written_description.py`.
