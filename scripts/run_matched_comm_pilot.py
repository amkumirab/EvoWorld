"""CLI runner for the P3.1 Matched-Core-Weight Evolutionary Communication Study.

Preserves historical P2-A artifacts in research_runs/echoes_p2a_pilot/ untouched and exports
verified Tick-0 matched-initialization results into a separate output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine.kernel import ComputeConfig  # noqa: E402
from backend.scenarios.matched_communication import (  # noqa: E402
    matched_communication_runs_to_csv,
    run_matched_communication_study,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run matched-core-weight communication comparison (M0 silent vs M1 emit-cost vs M2 full)."
    )
    parser.add_argument("--seeds", type=str, default="42,101,202,303", help="Comma-separated paired integer seeds")
    parser.add_argument("--ticks", type=int, default=1000, help="Horizon ticks per simulation arm")
    parser.add_argument(
        "--comm-init",
        choices=("zero_neutral", "matched_random"),
        default="zero_neutral",
        help="Initial communication slice mode while preserving identical core_v1 weights",
    )
    parser.add_argument(
        "--kernel",
        choices=("reference", "csr_only", "v4_fast"),
        default="v4_fast",
        help="Deterministic compute kernel mode",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="research_runs/p3_1_matched_comm_pilot",
        help="Output folder for JSON and CSV artifacts",
    )
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    kernel_map = {
        "reference": ComputeConfig.reference(),
        "csr_only": ComputeConfig.csr_only(),
        "v4_fast": ComputeConfig.v4_fast(),
    }
    res = run_matched_communication_study(
        seeds=seeds,
        max_ticks=args.ticks,
        comm_weight_init=args.comm_init,
        compute_config=kernel_map[args.kernel],
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "matched_comm_study_result.json"
    csv_path = out_dir / "matched_comm_runs.csv"
    json_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    csv_path.write_text(matched_communication_runs_to_csv(res), encoding="utf-8")

    print(
        f"[MatchedComm] Completed {len(res['runs'])} runs ({len(seeds)} seeds x 3 arms, {args.ticks} ticks) "
        f"in {res['total_wall_seconds']:.2f}s | Tick-0 parity={res['all_tick0_parity_passed']} | "
        f"max |energy_residual|={res['global_max_abs_energy_residual']:.3e}"
    )
    for arm_id, summary in res["arm_summaries"].items():
        print(
            f"  - {arm_id}: survival={summary['survival_rate']*100:.0f}%, "
            f"mean_pop={summary['mean_final_population']:.2f}, "
            f"mean_births={summary['mean_total_births']:.1f}, "
            f"mean_tx={summary['mean_signals_emitted']:.1f}, "
            f"mean_rx={summary['mean_signal_receptions']:.1f}"
        )
    print(f"[MatchedComm] Wrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
