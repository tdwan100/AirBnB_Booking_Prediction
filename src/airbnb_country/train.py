"""Train, evaluate, refit, and persist the Airbnb destination model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from airbnb_country.artifacts import save_training_result
from airbnb_country.evaluation import compact_metrics
from airbnb_country.modeling import TrainingConfig, run_training


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=Path, required=True, help="Labeled users CSV")
    parser.add_argument("--sessions", type=Path, required=True, help="Sessions CSV")
    parser.add_argument("--output", type=Path, required=True, help="Empty artifact directory")
    parser.add_argument("--trial-limit", type=int, default=defaults.trial_limit)
    parser.add_argument("--max-iterations", type=int, default=defaults.max_iterations)
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=defaults.early_stopping_rounds,
    )
    parser.add_argument("--top-k-categories", type=int, default=defaults.top_k_categories)
    parser.add_argument("--skip-linear", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = TrainingConfig(
        top_k_categories=args.top_k_categories,
        max_iterations=args.max_iterations,
        early_stopping_rounds=args.early_stopping_rounds,
        trial_limit=args.trial_limit,
        include_linear=not args.skip_linear,
        include_ablations=not args.skip_ablations,
    )
    started = perf_counter()
    result = run_training(args.users, args.sessions, config)
    runtime = perf_counter() - started
    metadata = save_training_result(
        result,
        args.output,
        users_path=args.users,
        sessions_path=args.sessions,
        total_runtime_seconds=runtime,
    )
    print(
        json.dumps(
            {
                "artifact": str(args.output),
                "model_version": metadata["model_version"],
                "selected_country_model": result.selected_name,
                "country_tuning": compact_metrics(result.selected_tune_metrics),
                "country_holdout": compact_metrics(result.selected_holdout_metrics),
                "booking_holdout": result.booking_holdout_metrics,
                "runtime_seconds": round(runtime, 3),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
