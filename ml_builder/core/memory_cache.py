"""App-wide memory cache layer — trades RAM for performance.

Provides:
- Dataset LRU cache: keeps loaded DataFrames in memory (~512MB budget)
- Execution results cache: port_values from completed runs, per tab

Budget: ~2GB total (app baseline <1GB, target ceiling ~3GB)
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional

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

        # --- Execution Results Cache (LRU, ~500MB) ---
        # Keeps port_values from completed pipeline runs so switching
        # back to a tab shows results instantly.
        self._execution_cache: OrderedDict[str, Dict] = OrderedDict()
        self._execution_cache_size: Dict[str, float] = {}  # tab_id -> MB
        self._execution_cache_mb: float = 0.0
        self._execution_cache_limit_mb: float = 500.0

        # --- Stats ---
        self._cache_hits = 0
        self._cache_misses = 0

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
    @staticmethod
    def _estimate_mb(value, _seen: set = None) -> float:
        """Recursively estimate the in-memory size of a port value in MB.

        Handles DataFrames, Series, NumPy arrays, dicts, and lists with
        object-identity deduplication so shared objects are not double-counted.
        Falls back to sys.getsizeof for everything else.
        """
        import sys
        import numpy as np
        import pandas as pd

        if _seen is None:
            _seen = set()
        obj_id = id(value)
        if obj_id in _seen:
            return 0.0
        _seen.add(obj_id)
        try:
            if isinstance(value, pd.DataFrame):
                return value.memory_usage(deep=True).sum() / (1024 * 1024)
            if isinstance(value, pd.Series):
                return value.memory_usage(deep=True) / (1024 * 1024)
            if isinstance(value, np.ndarray):
                return value.nbytes / (1024 * 1024)
            if isinstance(value, dict):
                return sum(
                    MemoryCacheLayer._estimate_mb(v, _seen) for v in value.values()
                )
            if isinstance(value, (list, tuple)):
                return sum(MemoryCacheLayer._estimate_mb(v, _seen) for v in value)
            return sys.getsizeof(value) / (1024 * 1024)
        except Exception:
            return 0.001

    def cache_execution_results(self, tab_id: str, port_values: Dict) -> None:
        """Cache execution results for a tab with LRU eviction.

        Args:
            tab_id: Unique tab identifier
            port_values: Dict of (node_id, port_name) -> value from executor
        """
        size_mb: float = sum(
            self._estimate_mb(v) for v in port_values.values()
        )

        with self._lock:
            # Remove existing entry first to avoid double-counting its size.
            if tab_id in self._execution_cache:
                old_size = self._execution_cache_size.pop(tab_id, 0.0)
                self._execution_cache.pop(tab_id)
                self._execution_cache_mb -= old_size

            # Evict LRU entries until we have room.
            while (
                self._execution_cache_mb + size_mb > self._execution_cache_limit_mb
                and self._execution_cache
            ):
                evicted_id, _ = self._execution_cache.popitem(last=False)
                evicted_size = self._execution_cache_size.pop(evicted_id, 0.0)
                self._execution_cache_mb -= evicted_size
                logger.debug(
                    "Evicted execution cache for tab '%s' (%.1fMB)", evicted_id, evicted_size
                )

            self._execution_cache[tab_id] = port_values
            self._execution_cache_size[tab_id] = size_mb
            self._execution_cache_mb += size_mb

    def get_execution_results(self, tab_id: str) -> Optional[Dict]:
        """Get cached execution results for a tab, promoting it to most-recently-used."""
        with self._lock:
            if tab_id in self._execution_cache:
                self._execution_cache.move_to_end(tab_id)
                return self._execution_cache[tab_id]
            return None

    def clear_execution_results(self, tab_id: str) -> None:
        """Clear cached execution results for a tab."""
        with self._lock:
            if tab_id in self._execution_cache:
                size = self._execution_cache_size.pop(tab_id, 0.0)
                self._execution_cache_mb -= size
                self._execution_cache.pop(tab_id)

    # ----------------------------------------------------------- Memory stats
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get current memory cache statistics."""
        with self._lock:
            return {
                "dataset_cache_mb": self._dataset_cache_mb,
                "dataset_cache_count": len(self._dataset_cache),
                "dataset_cache_limit_mb": self._dataset_cache_limit_mb,
                "execution_cache_mb": self._execution_cache_mb,
                "execution_cache_count": len(self._execution_cache),
                "execution_cache_limit_mb": self._execution_cache_limit_mb,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
            }

    def get_total_usage_mb(self) -> float:
        """Return total tracked cache memory usage in MB."""
        with self._lock:
            return self._dataset_cache_mb + self._execution_cache_mb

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
                self._execution_cache_size.clear()
                self._execution_cache_mb = 0.0
                logger.info("Memory pressure level %d: cleared execution cache", level)

            if level >= 3:
                self._dataset_cache.clear()
                self._dataset_cache_mb = 0.0
                self._execution_cache.clear()
                self._execution_cache_size.clear()
                self._execution_cache_mb = 0.0
                logger.info("Memory pressure level %d: cleared all caches", level)


def get_global_memory_cache() -> Optional[MemoryCacheLayer]:
    """Get the global memory cache instance."""
    return _global_memory_cache


def set_global_memory_cache(cache: MemoryCacheLayer) -> None:
    """Set the global memory cache instance."""
    global _global_memory_cache
    _global_memory_cache = cache
