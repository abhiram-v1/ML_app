"""meta_optimizer.py — Warm-start hyperparameter proposal engine.

Loads the trained XGBoost meta-model from optimization_memory/ and proposes
the most promising initial hyperparameter candidates for a given dataset before
any real cross-validation trials are run.

Usage (within advanced_ml_exec.py or any optimizer):

    from ml_builder.core.meta_optimizer import MetaOptimizer

    opt = MetaOptimizer()
    if opt.is_available():
        warm_starts = opt.propose_candidates(
            dataset_meta=meta_features,   # from build_dataset_meta_features()
            problem_type="classification",
            scoring="roc_auc",
            n_candidates=5,
        )
        # Seed your trial queue with warm_starts before random sampling begins
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "optimization_memory" / "xgboost_meta_model.joblib"

# Number of Sobol candidates to score internally before picking the top-n.
_PROPOSAL_POOL = 512


class MetaOptimizer:
    """Warm-start proposal engine backed by the trained meta-model.

    Attributes
    ----------
    model_path : Path
        Path to the ``xgboost_meta_model.joblib`` artifact.
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self._model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._bundle: Optional[Dict[str, Any]] = None
        self._load_error: Optional[str] = None
        self._try_load()

    # ── Public API ──────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if a trained meta-model was successfully loaded."""
        return self._bundle is not None

    def propose_candidates(
        self,
        dataset_meta: Dict[str, Any],
        problem_type: str,
        scoring: str,
        n_candidates: int = 5,
        seed: int = 0,
    ) -> List[Dict[str, Any]]:
        """Return top-n XGBoost param dicts ranked by predicted score-rank.

        Parameters
        ----------
        dataset_meta:
            Dict returned by ``build_dataset_meta_features()``.
        problem_type:
            ``"classification"`` or ``"regression"``.
        scoring:
            sklearn scorer name (e.g. ``"roc_auc"``, ``"neg_root_mean_squared_error"``).
        n_candidates:
            How many param dicts to return.
        seed:
            Random seed for the Sobol candidate pool.

        Returns
        -------
        List of param dicts, best predicted first.  Empty list if the meta-model
        is unavailable or prediction fails.
        """
        if not self.is_available():
            return []
        try:
            return self._rank_candidates(dataset_meta, problem_type, scoring,
                                         n_candidates, seed)
        except Exception as exc:  # never crash the optimizer
            import warnings
            warnings.warn(f"MetaOptimizer.propose_candidates failed: {exc}", stacklevel=2)
            return []

    def validation_rmse(self) -> Optional[float]:
        """Return the leave-task-out RMSE recorded when the model was trained."""
        if self._bundle is None:
            return None
        return self._bundle.get("validation", {}).get("rmse")

    def feature_contract(self) -> Optional[str]:
        """Human-readable string describing the expected input feature set."""
        if self._bundle is None:
            return None
        return self._bundle.get("feature_contract")

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _try_load(self) -> None:
        try:
            import joblib  # noqa: PLC0415
            if not self._model_path.exists():
                self._load_error = f"Model file not found: {self._model_path}"
                return
            self._bundle = joblib.load(self._model_path)
        except Exception as exc:
            self._load_error = str(exc)

    def _rank_candidates(
        self,
        dataset_meta: Dict[str, Any],
        problem_type: str,
        scoring: str,
        n_candidates: int,
        seed: int,
    ) -> List[Dict[str, Any]]:
        model = self._bundle["model"]  # sklearn Pipeline: DictVectorizer + XGBRegressor

        # Build a pool of Sobol-sampled param candidates
        param_pool = list(_sobol_param_pool(_PROPOSAL_POOL, seed))

        # Build flat feature dicts for each candidate
        feature_dicts = [
            _make_feature_dict(dataset_meta, problem_type, scoring, params)
            for params in param_pool
        ]

        # Score all at once (vectorized predict is fast)
        predicted_ranks = model.predict(feature_dicts)

        # Sort descending (rank 1.0 = best performing config)
        indexed = sorted(enumerate(predicted_ranks), key=lambda x: x[1], reverse=True)
        top_indices = [idx for idx, _ in indexed[:n_candidates]]
        return [param_pool[i] for i in top_indices]


# ── Module-level helpers ─────────────────────────────────────────────────────

def _make_feature_dict(
    dataset_meta: Dict[str, Any],
    problem_type: str,
    scoring: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Flatten dataset_meta + params into the same schema used during training."""
    flat: Dict[str, Any] = {
        "problem_type": problem_type,
        "scoring": scoring,
    }
    _flatten_into(flat, "dataset", dataset_meta)
    _flatten_into(flat, "param", params)
    return flat


def _flatten_into(output: Dict[str, Any], prefix: str, value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "target":
                continue
            _flatten_into(output, f"{prefix}.{key}", child)
    elif isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            value = None
        output[prefix] = value


def _sobol_param_pool(n: int, seed: int) -> List[Dict[str, Any]]:
    """Generate n XGBoost param dicts using a Sobol sequence."""
    try:
        from scipy.stats import qmc  # noqa: PLC0415
        sobol = qmc.Sobol(d=8, scramble=True, seed=seed)
        raw = sobol.random(n)
        return [_sobol_row_to_params(raw[i]) for i in range(n)]
    except ImportError:
        rng = random.Random(seed)
        return [_random_params(rng) for _ in range(n)]


def _sobol_row_to_params(u: "Any") -> Dict[str, Any]:
    return {
        "n_estimators":     int(round(80 + u[0] * (700 - 80))),
        "max_depth":        int(round(2 + u[1] * (10 - 2))),
        "learning_rate":    round(_inv_log_uniform(u[2], 0.01, 0.30), 6),
        "subsample":        round(0.55 + u[3] * (1.0 - 0.55), 6),
        "colsample_bytree": round(0.55 + u[4] * (1.0 - 0.55), 6),
        "min_child_weight": round(_inv_log_uniform(u[5], 0.5, 12.0), 6),
        "reg_alpha":        round(_inv_log_uniform(u[6], 1e-6, 5.0), 8),
        "reg_lambda":       round(_inv_log_uniform(u[7], 0.1, 20.0), 6),
        "gamma":            0.0,
    }


def _random_params(rng: random.Random) -> Dict[str, Any]:
    def lu(lo: float, hi: float) -> float:
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return {
        "n_estimators":     rng.randint(80, 700),
        "max_depth":        rng.randint(2, 10),
        "learning_rate":    round(lu(0.01, 0.30), 6),
        "subsample":        round(rng.uniform(0.55, 1.0), 6),
        "colsample_bytree": round(rng.uniform(0.55, 1.0), 6),
        "min_child_weight": round(lu(0.5, 12.0), 6),
        "reg_alpha":        round(lu(1e-6, 5.0), 8),
        "reg_lambda":       round(lu(0.1, 20.0), 6),
        "gamma":            0.0,
    }


def _inv_log_uniform(u: float, low: float, high: float) -> float:
    return math.exp(math.log(low) + u * (math.log(high) - math.log(low)))
