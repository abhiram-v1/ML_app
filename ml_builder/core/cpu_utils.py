"""CPU parallelism helpers for classical ML training.

Maps the app's power profile to a scikit-learn/joblib ``n_jobs`` value so
estimators that support parallel fitting use multiple cores, while still
honouring the user's power settings (mirrors the torch-thread mapping in
executors/dl_exec.py).
"""

from __future__ import annotations

import os

from .config_manager import get_global_config_manager


def effective_n_jobs() -> int:
    """Return the n_jobs value for the current power profile.

    minimum -> 1 (single core, keep the machine quiet)
    default -> half the cores (leave headroom for the GUI and OS)
    maximum -> -1 (all cores)
    """
    cm = get_global_config_manager()
    power = (cm.get_power_profile() or "default") if cm else "default"
    if power == "minimum":
        return 1
    if power == "maximum":
        return -1
    return max(1, (os.cpu_count() or 2) // 2)
