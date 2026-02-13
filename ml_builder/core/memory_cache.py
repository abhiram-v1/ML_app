"""App-wide memory cache layer — trades RAM for performance.

Provides:
- Dataset LRU cache: keeps loaded DataFrames in memory (~512MB budget)
- Executor warm pool: pre-warmed PipelineExecutor for instant tab activation
- Execution results cache: port_values from completed runs, per tab
- Import warmth: heavy modules pre-imported at startup

Budget: ~2GB total (app baseline <1GB, target ceiling ~3GB)
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Set

logger = logging.getLogger(__name__)

# Singleton
_global_memory_cache: Optional[MemoryCacheLayer] = None


class MemoryCacheLayer:
    """Central memory cache — trades RAM for performance.

    Thread-safe for cross-thread access from worker threads.
    """

    def __init__(self, budget_mb: int = 2048) -> None:
        self._budget_mb = budget_mb
        self._lock = threading.Lock()

        # --- Dataset Cache (LRU, ~512MB) ---
        self._dataset_cache: OrderedDict[str, Any] = OrderedDict()
        self._dataset_cache_mb: float = 0.0
        self._dataset_cache_limit_mb: float = 512.0

        # --- Execution Results Cache (per tab_id) ---
        # Keeps port_values from completed pipeline runs so switching
        # back to a tab shows results instantly.
        self._execution_cache: Dict[str, Dict] = {}
        self._execution_cache_limit_mb: float = 500.0

        # --- Import Warmth ---
        self._warmed_imports: Set[str] = set()
        self._warmup_done = threading.Event()

        # --- Stats ---
        self._cache_hits = 0
        self._cache_misses = 0

    # -------------------------------------------------------------- Warmup
    def warm_up(self) -> None:
        """Background warm-up at app startup. Non-blocking."""
        t = threading.Thread(target=self._background_warmup, daemon=True, name="MemoryWarmup")
        t.start()

    def _background_warmup(self) -> None:
        """Import heavy modules in background thread."""
        import importlib

        heavy_modules = [
            "numpy",
            "pandas",
            "sklearn",
            "sklearn.ensemble",
            "sklearn.model_selection",
            "sklearn.preprocessing",
            "scipy",
            "scipy.stats",
        ]
        for mod in heavy_modules:
            try:
                importlib.import_module(mod)
                self._warmed_imports.add(mod)
            except ImportError:
                pass
            except Exception:
                pass

        self._warmup_done.set()
        logger.debug("Memory cache warmup complete: %s modules loaded", len(self._warmed_imports))

    def is_warm(self) -> bool:
        """Check if background warmup is complete."""
        return self._warmup_done.is_set()

    # -------------------------------------------------------- Dataset cache
    def cache_dataset(self, dataset_id: str, df: Any) -> None:
        """Cache a DataFrame. Evicts LRU entries if over budget.

        Args:
            dataset_id: Unique dataset identifier
            df: pandas DataFrame to cache
        """
        try:
            size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        except Exception:
            return

        with self._lock:
            # Evict until we have room
            while (
                self._dataset_cache_mb + size_mb > self._dataset_cache_limit_mb
                and self._dataset_cache
            ):
                evicted_id, evicted_df = self._dataset_cache.popitem(last=False)
                try:
                    evicted_size = evicted_df.memory_usage(deep=True).sum() / (1024 * 1024)
                except Exception:
                    evicted_size = 0
                self._dataset_cache_mb -= evicted_size
                logger.debug("Evicted dataset '%s' from cache (%.1fMB)", evicted_id, evicted_size)

            self._dataset_cache[dataset_id] = df
            self._dataset_cache_mb += size_mb
            logger.debug(
                "Cached dataset '%s' (%.1fMB), total cache: %.1fMB",
                dataset_id, size_mb, self._dataset_cache_mb,
            )

    def get_cached_dataset(self, dataset_id: str) -> Any:
        """Get a cached DataFrame, moving it to most-recently-used.

        Returns:
            DataFrame or None if not cached.
        """
        with self._lock:
            if dataset_id in self._dataset_cache:
                self._dataset_cache.move_to_end(dataset_id)
                self._cache_hits += 1
                return self._dataset_cache[dataset_id]
            self._cache_misses += 1
            return None

    def invalidate_dataset(self, dataset_id: str) -> None:
        """Remove a dataset from cache (e.g., after deletion)."""
        with self._lock:
            if dataset_id in self._dataset_cache:
                df = self._dataset_cache.pop(dataset_id)
                try:
                    size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
                except Exception:
                    size_mb = 0
                self._dataset_cache_mb -= size_mb

    # ------------------------------------------------- Execution results cache
    def cache_execution_results(self, tab_id: str, port_values: Dict) -> None:
        """Cache execution results for a tab.

        Args:
            tab_id: Unique tab identifier
            port_values: Dict of (node_id, port_name) -> value from executor
        """
        with self._lock:
            self._execution_cache[tab_id] = port_values

    def get_execution_results(self, tab_id: str) -> Optional[Dict]:
        """Get cached execution results for a tab."""
        with self._lock:
            return self._execution_cache.get(tab_id)

    def clear_execution_results(self, tab_id: str) -> None:
        """Clear cached execution results for a tab."""
        with self._lock:
            self._execution_cache.pop(tab_id, None)

    # ----------------------------------------------------------- Memory stats
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get current memory cache statistics."""
        with self._lock:
            return {
                "dataset_cache_mb": self._dataset_cache_mb,
                "dataset_cache_count": len(self._dataset_cache),
                "dataset_cache_limit_mb": self._dataset_cache_limit_mb,
                "execution_cache_count": len(self._execution_cache),
                "warmed_imports": len(self._warmed_imports),
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "warmup_done": self._warmup_done.is_set(),
            }

    def get_total_usage_mb(self) -> float:
        """Estimate total cache memory usage in MB."""
        with self._lock:
            total = self._dataset_cache_mb
            # Rough estimate for execution cache
            for port_values in self._execution_cache.values():
                total += len(port_values) * 0.01  # ~10KB per entry rough estimate
            return total

    # ---------------------------------------------------- Memory pressure
    def apply_memory_pressure(self, level: int = 1) -> None:
        """Reduce memory usage based on pressure level.

        Levels:
            1: Evict oldest 50% of dataset cache
            2: Clear all execution caches
            3: Clear everything (emergency)
        """
        with self._lock:
            if level >= 1:
                # Evict oldest half of dataset cache
                to_evict = len(self._dataset_cache) // 2
                for _ in range(to_evict):
                    if self._dataset_cache:
                        evicted_id, evicted_df = self._dataset_cache.popitem(last=False)
                        try:
                            self._dataset_cache_mb -= evicted_df.memory_usage(deep=True).sum() / (1024 * 1024)
                        except Exception:
                            pass
                logger.info("Memory pressure level %d: evicted %d datasets", level, to_evict)

            if level >= 2:
                self._execution_cache.clear()
                logger.info("Memory pressure level %d: cleared execution cache", level)

            if level >= 3:
                self._dataset_cache.clear()
                self._dataset_cache_mb = 0
                self._execution_cache.clear()
                logger.info("Memory pressure level %d: cleared all caches", level)


def get_global_memory_cache() -> Optional[MemoryCacheLayer]:
    """Get the global memory cache instance."""
    return _global_memory_cache


def set_global_memory_cache(cache: MemoryCacheLayer) -> None:
    """Set the global memory cache instance."""
    global _global_memory_cache
    _global_memory_cache = cache
