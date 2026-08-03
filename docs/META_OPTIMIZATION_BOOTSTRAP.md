# XGBoost Meta-Optimization Bootstrap

Mielin can use OpenML tasks to build an optimization-memory table for future
warm-started Bayesian optimization. The first bootstrap does not assume OpenML
already contains app-ready XGBoost optimizer memories. It pulls OpenML tasks,
runs controlled XGBoost trials locally, stores trial metadata, and trains a
small meta-model that predicts promising hyperparameter regions from dataset
meta-features.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Seed Run

```powershell
python scripts\bootstrap_xgboost_meta_openml.py --tasks 3 4 10 --trials-per-task 2 --cv 2 --max-rows 1200
```

The script writes local artifacts under `optimization_memory/`:

- `xgboost_trials.jsonl`: raw trial history with dataset metadata, OpenML-style
  feature profiles, sampled XGBoost params, scores, runtime, and failures.
- `xgboost_meta_train.csv`: flattened training table for inspection.
- `xgboost_meta_model.joblib`: first warm-start model.

The meta-model is trained against `within_task_score_rank`, not raw score. That
matters because OpenML tasks can use different metrics and difficulty levels.
For each task, the worst sampled XGBoost configuration is ranked near `0.0` and
the best sampled configuration is ranked near `1.0`.

The meta-model's own hyperparameters are tuned with leave-task-out validation
when enough successful trials exist. This avoids tuning the tuner against rows
from the same dataset it is being evaluated on.

## Expanding The Memory

Use more tasks and more trials once the bootstrap is behaving:

```powershell
python scripts\bootstrap_xgboost_meta_openml.py --tasks 3 4 10 <more-task-ids> --trials-per-task 25 --cv 3 --max-rows 8000 --skip-existing
```

The app can later use `xgboost_meta_model.joblib` to propose initial points for
Bayesian optimizers. The Bayesian layer should still verify candidates with real
cross-validation on the current dataset; the meta-model is a starting signal,
not the final judge.
