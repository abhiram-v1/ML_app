"""validate_meta_warmstart.py — Measure warm-start benefit of the meta-model.

Runs a controlled A/B experiment on held-out OpenML tasks:
  A) 30 random Sobol trials (no warm-start)
  B) 5 meta-model warm-start trials + 25 Sobol trials

Reports: best score at checkpoints 5, 10, 15, 20, 30.
Ship criterion: warm-start arm reaches A's 30-trial best in ≤ 20 trials (≥33% reduction).

Usage:
    python scripts/validate_meta_warmstart.py --tasks 12 24 28 32 41 43 45 146 167 168
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

from ml_builder.core.openml_profile import build_dataset_meta_features
from ml_builder.core.meta_optimizer import MetaOptimizer, _sobol_param_pool
from scripts.bootstrap_xgboost_meta_openml import (
    load_openml_task,
    build_preprocessor,
    infer_problem_type,
    default_metric,
    maybe_sample_rows,
)

CHECKPOINTS = [5, 10, 15, 20, 30]
N_TOTAL_TRIALS = 30
N_WARM_STARTS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate meta-model warm-start benefit.")
    parser.add_argument("--tasks", type=int, nargs="+", required=True,
                        help="Held-out OpenML task IDs (should NOT be in training set).")
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--max-rows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=99)
    return parser.parse_args()


def evaluate_params(X: pd.DataFrame, y: pd.Series, problem_type: str,
                    params: Dict[str, Any], scoring: str, cv: int, rng: random.Random) -> float:
    ep = dict(params, random_state=rng.randint(1, 1_000_000), n_jobs=1, verbosity=0)
    if problem_type == "classification":
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), name=y.name)
        est = XGBClassifier(**ep, eval_metric="logloss", tree_method="hist")
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True,
                                      random_state=rng.randint(1, 1_000_000))
    else:
        est = XGBRegressor(**ep, objective="reg:squarederror", tree_method="hist")
        cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=rng.randint(1, 1_000_000))
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", est)])
    return float(np.nanmean(cross_val_score(pipe, X, y, scoring=scoring, cv=cv_splitter, n_jobs=1)))


def run_arm(label: str, trials: List[Dict[str, Any]], X: pd.DataFrame, y: pd.Series,
            problem_type: str, scoring: str, cv: int, rng: random.Random) -> Dict[int, float]:
    best_score = -np.inf
    checkpoint_bests: Dict[int, float] = {}
    for i, params in enumerate(trials, start=1):
        score = evaluate_params(X, y, problem_type, params, scoring, cv, rng)
        if score > best_score:
            best_score = score
        if i in CHECKPOINTS:
            checkpoint_bests[i] = best_score
            print(f"    [{label}] trial {i:2d}: score={score:.5f}  best={best_score:.5f}")
    return checkpoint_bests


def main() -> int:
    args = parse_args()
    optimizer = MetaOptimizer()
    if not optimizer.is_available():
        print("ERROR: Meta-model not found. Run bootstrap_xgboost_meta_openml.py first.")
        return 1

    print(f"Meta-model validation RMSE (leave-task-out): {optimizer.validation_rmse()}")
    print(f"Running on {len(args.tasks)} held-out tasks | {N_TOTAL_TRIALS} trials each\n")

    all_results = []
    rng = random.Random(args.seed)

    for task_id in args.tasks:
        print(f"═══ Task {task_id} ═══")
        task_info = load_openml_task(task_id)
        X, y = maybe_sample_rows(task_info["X"], task_info["y"], args.max_rows, rng)
        df_meta = X.copy()
        df_meta[task_info["target"]] = y
        dataset_meta = build_dataset_meta_features(df_meta, task_info["target"])
        problem_type = task_info["problem_type"]
        scoring = default_metric(problem_type, y)

        # ── Arm A: pure Sobol (no warm-start) ───────────────────────────────
        pool_a = _sobol_param_pool(N_TOTAL_TRIALS, seed=rng.randint(0, 99999))
        print("  Arm A (no warm-start):")
        a_results = run_arm("A", pool_a, X, y, problem_type, scoring, args.cv, rng)

        # ── Arm B: meta warm-starts first, then Sobol ───────────────────────
        warm = optimizer.propose_candidates(dataset_meta, problem_type, scoring,
                                            n_candidates=N_WARM_STARTS, seed=rng.randint(0, 99999))
        filler = _sobol_param_pool(N_TOTAL_TRIALS - N_WARM_STARTS, seed=rng.randint(0, 99999))
        pool_b = warm + filler
        print("  Arm B (warm-start):")
        b_results = run_arm("B", pool_b, X, y, problem_type, scoring, args.cv, rng)

        target_score = a_results[N_TOTAL_TRIALS]
        trials_to_match = None
        for cp in CHECKPOINTS:
            if b_results.get(cp, -np.inf) >= target_score:
                trials_to_match = cp
                break

        reduction = (
            (N_TOTAL_TRIALS - trials_to_match) / N_TOTAL_TRIALS * 100
            if trials_to_match else 0
        )
        print(f"  → A best@30={target_score:.5f}  B matched at trial {trials_to_match}  "
              f"reduction={reduction:.0f}%\n")
        all_results.append({
            "task_id": task_id,
            "a_best": target_score,
            "b_matched_at": trials_to_match,
            "reduction_pct": reduction,
        })

    # ── Summary ──────────────────────────────────────────────────────────────
    print("═" * 50)
    print("SUMMARY")
    matched = [r for r in all_results if r["b_matched_at"] is not None]
    avg_reduction = np.mean([r["reduction_pct"] for r in matched]) if matched else 0
    print(f"Tasks where warm-start matched A@30: {len(matched)}/{len(all_results)}")
    print(f"Avg trial reduction: {avg_reduction:.1f}%")
    print(f"Ship criterion (≥33%): {'✓ PASS' if avg_reduction >= 33 else '✗ FAIL'}")

    for r in all_results:
        status = f"matched at {r['b_matched_at']} ({r['reduction_pct']:.0f}% reduction)" \
            if r["b_matched_at"] else "never matched"
        print(f"  task {r['task_id']}: {status}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
