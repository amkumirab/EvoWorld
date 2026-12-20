"""Reproducible CLI runner for EvoWorld V3.1.3 controlled neuroevolution ablation studies.

Usage examples:
  .venv\\Scripts\\python.exe scripts\\run_ablation_study.py --profile smoke
  .venv\\Scripts\\python.exe scripts\\run_ablation_study.py --profile pilot --workers 4 --out examples/ablation_pilot_results
  .venv\\Scripts\\python.exe scripts\\run_ablation_study.py --profile full --workers 4 --out examples/ablation_full_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scenarios.neuroevolution_study import (
    ablation_raw_to_csv,
    ablation_summary_to_csv,
    get_study_profiles,
    resume_ablation_study,
    run_neuroevolution_ablation_study,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EvoWorld controlled neuroevolution ablation study.")
    parser.add_argument(
        "--profile",
        choices=sorted(get_study_profiles().keys()),
        default="pilot",
        help="Study scale profile (smoke=2 seeds, pilot=8 seeds, full=20 seeds).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker process count.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "examples" / "ablation_pilot_results"),
        help="Output directory for JSON & CSV artifacts.",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Optional explicit list of group IDs to include.",
    )
    parser.add_argument("--max-ticks", type=int, default=None, help="Override simulation tick horizon.")
    parser.add_argument("--pop", type=int, default=None, help="Override initial population size.")
    parser.add_argument("--no-benchmarks", action="store_true", help="Skip arena benchmarks cleanly.")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Durable cell checkpoint interval in simulation ticks (default: 100).",
    )
    parser.add_argument(
        "--campaigns-root",
        type=str,
        default=None,
        help="Directory for durable ablation campaign manifests and cell checkpoints.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Existing study_id to resume after interruption or crash.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        print(f"Resuming EvoWorld ablation study: study_id={args.resume}, workers={args.workers}")
        study = resume_ablation_study(
            args.resume,
            campaigns_root=args.campaigns_root,
            parallel_workers=args.workers,
        )
    else:
        print(f"Starting EvoWorld ablation study: profile={args.profile}, workers={args.workers}")
        study = run_neuroevolution_ablation_study(
            profile=args.profile,
            group_ids=args.groups,
            max_ticks=args.max_ticks,
            population_size=args.pop,
            evaluate_benchmarks=not args.no_benchmarks,
            parallel_workers=args.workers,
            checkpoint_interval=args.checkpoint_interval,
            campaigns_root=args.campaigns_root,
        )

    prof_tag = study.get("profile", args.profile)
    json_path = out_dir / f"ablation_{prof_tag}_study.json"
    raw_csv_path = out_dir / f"ablation_{prof_tag}_raw.csv"
    summary_csv_path = out_dir / f"ablation_{prof_tag}_summary.csv"

    json_path.write_text(json.dumps(study, indent=2), encoding="utf-8")
    raw_csv_path.write_text(ablation_raw_to_csv(study), encoding="utf-8")
    summary_csv_path.write_text(ablation_summary_to_csv(study), encoding="utf-8")

    print(
        f"Completed {study['completed_runs']}/{study['scheduled_runs']} runs in {study['wall_seconds']}s "
        f"(paired_init_verified={study['paired_initialization_verified']})"
    )
    for gid in study["group_order"]:
        gs = study["group_summaries"][gid]
        print(
            f"  {gs['short_label']:>7} ({gs['n_completed']}/{gs['n_scheduled']}): "
            f"pop_mean={gs['final_population']['mean']} | ext_rate={gs['extinction_rate']} | "
            f"max_gen={gs['historical_max_generation']['mean']} | "
            f"late_comp={gs['late_composite_score']['mean']} | "
            f"delta_comp={gs['composite_improvement_delta']['mean']} | "
            f"late_unseen={gs['late_unseen_score']['mean']}"
        )
    print(f"Wrote artifacts to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
