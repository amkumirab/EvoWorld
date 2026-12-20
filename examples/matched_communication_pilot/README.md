# Matched-Core-Weight Communication Pilot (Exploratory)

This directory contains the **historical exploratory pilot dataset** from `V4.0.0-rc.2-pre1` (recorded as `4.0.0-rc.2` in the archived JSON) (`4` paired seeds × `3` arms × `1,000` ticks), preserved byte-for-byte for provenance. It is distinct from a newly executed `V4.0.0` reproduction run.

## Reproduction Command

With the virtual environment activated (or substituting `.\.venv\Scripts\python.exe` on Windows / `./.venv/bin/python` on Linux/macOS):

```bash
python scripts/run_matched_comm_pilot.py --seeds 42,101,202,303 --ticks 1000 --comm-init matched_random --kernel v4_fast --out research_runs/matched_comm
```

Parameters recorded in the archived dataset:
- `seeds`: `42,101,202,303`
- `ticks`: `1000`
- `comm_weight_init`: `matched_random`
- `kernel`: `v4_fast`

## Files
- `matched_comm_runs.csv`: Per-seed outcomes across all three experimental arms (`M0_matched_silent_core`, `M1_matched_emit_cost_only`, `M2_matched_full_signaling`).
- `matched_comm_study_result.json`: Summary statistics, Tick-0 parity checks (`all_tick0_parity_passed = true`), paired differences, Cohen's `dz`, Wilcoxon tests, and Holm–Bonferroni adjustments to the paired t-test p-values across the reported contrasts and metrics.

The archived JSON refers to an earlier P2-A result directory, `research_runs/echoes_p2a_pilot/`. Its raw data are outside this source distribution. That older pilot used different topology initialization.

## Scientific Scope and Interpretation Notes
- **Exploratory only (`n = 4` paired seeds):** The smallest Holm-adjusted paired t-test p-value is `0.164215`, above `0.05`. A confirmatory study would require preregistered comparisons and a justified sample size and horizon.
- **Reception-cost confound:** Comparing `M2_matched_full_signaling` (reception enabled) against `M1_matched_emit_cost_only` (reception disabled) measures the **combined consequences of available signal information and reception-related metabolic costs (`sensory_maintenance_cost`)**, not the isolated informational benefit of communication.
- **Energy conservation:** Maximum absolute per-tick Stage 8 residual across all 12 runs was `8.555e-12` (`< 1e-9`).
- **No semantic language claim:** Signals consist strictly of bounded local pulse intensities and directional gradients.
