"""Performance manager for UI optimization.

Provides centralized control for:
- Low-resource mode during training (reduces UI update frequency)
- Frame rate throttling for hover/mouse events
- Debounced updates to prevent excessive repaints
- Dynamic resource allocation between UI and training

Usage:
    from .performance_manager import get_performance_manager
    pm = get_performance_manager()
    
    # During training start
    pm.enter_training_mode()
    
    # During training end
    pm.exit_training_mode()
    
    # For throttled updates
    if pm.should_update("hover_effect"):
        widget.update()
"""

from __future__ import annotations

import time
import threading
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Dict, Optional, Set
from weakref import WeakSet

from PySide6.QtCore import QObject, QTimer, Signal


class PerformanceMode(Enum):
    """UI performance modes."""
    NORMAL = auto()      # Full visual fidelity, all updates enabled
    TRAINING = auto()    # Reduced UI updates, prioritize training resources
    MINIMAL = auto()     # Minimal updates, for heavy GPU training


@dataclass(frozen=True)
class PerformanceLimits:
    """Performance limits for each mode."""
    # Minimum interval between updates (ms)
    hover_update_interval: int = 16      # ~60 FPS
    graph_update_interval: int = 200     # 5 Hz for training graphs
    resource_sample_interval: int = 500  # 2 Hz for resource monitoring
    
    # Feature toggles
    enable_hover_effects: bool = True
    enable_antialiasing: bool = True
    enable_animations: bool = True
    enable_grid_lines: bool = True
    
    # Throttling
    max_redraws_per_second: int = 60


# Predefined limits for each mode
PERFORMANCE_LIMITS: Dict[PerformanceMode, PerformanceLimits] = {
    PerformanceMode.NORMAL: PerformanceLimits(
        hover_update_interval=16,     # 60 FPS
        graph_update_interval=200,    # 5 Hz
        resource_sample_interval=500, # 2 Hz
        enable_hover_effects=True,
        enable_antialiasing=True,
        enable_animations=True,
        enable_grid_lines=True,
        max_redraws_per_second=60,
    ),
    PerformanceMode.TRAINING: PerformanceLimits(
        hover_update_interval=50,     # 20 FPS for hover
        graph_update_interval=250,    # 4 Hz for graphs
        resource_sample_interval=1000, # 1 Hz for resources
        enable_hover_effects=True,    # Keep hover for usability
        enable_antialiasing=True,     # Keep antialiasing
        enable_animations=False,      # Disable animations
        enable_grid_lines=True,       # Keep grid
        max_redraws_per_second=30,    # Cap at 30 FPS
    ),
    PerformanceMode.MINIMAL: PerformanceLimits(
        hover_update_interval=100,    # 10 FPS for hover
        graph_update_interval=500,    # 2 Hz for graphs
        resource_sample_interval=2000, # 0.5 Hz for resources
        enable_hover_effects=False,   # Disable hover effects
        enable_antialiasing=False,    # Disable antialiasing
        enable_animations=False,      # Disable animations
        enable_grid_lines=False,      # Disable grid
        max_redraws_per_second=15,    # Cap at 15 FPS
    ),
}


class ThrottledUpdater:
    """Throttles update calls to prevent excessive repaints.
    
    Thread-safe implementation for use from both UI and training threads.
    """
    
    def __init__(self, min_interval_ms: int = 16) -> None:
        self._min_interval_ms = min_interval_ms
        self._last_update_times: Dict[str, float] = {}
        self._lock = threading.Lock()
        
    def set_interval(self, interval_ms: int) -> None:
        """Update the minimum interval between updates."""
        self._min_interval_ms = max(1, interval_ms)
    
    def should_update(self, key: str = "default") -> bool:
        """Check if enough time has passed since last update for this key.
        
        Args:
            key: Identifier for the update source (e.g., "hover", "connection")
            
        Returns:
            True if update should proceed, False if throttled
        """
        current_time = time.perf_counter() * 1000  # Convert to ms
        
        with self._lock:
            last_time = self._last_update_times.get(key, 0)
            
            if current_time - last_time >= self._min_interval_ms:
                self._last_update_times[key] = current_time
                return True
            return False
    
    def reset(self, key: Optional[str] = None) -> None:
        """Reset throttle timers.
        
        Args:
            key: Specific key to reset, or None to reset all
        """
        with self._lock:
            if key is None:
                self._last_update_times.clear()
            elif key in self._last_update_times:
                del self._last_update_times[key]


class PerformanceManager(QObject):
    """Central manager for UI performance optimization.
    
    Signals:
        mode_changed: Emitted when performance mode changes
        limits_changed: Emitted when performance limits are updated
    """
    
    mode_changed = Signal(PerformanceMode)
    limits_changed = Signal(PerformanceLimits)
    
    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        
        self._mode = PerformanceMode.NORMAL
        self._limits = PERFORMANCE_LIMITS[PerformanceMode.NORMAL]
        
        # Throttled update managers for different UI components
        self._hover_throttle = ThrottledUpdater(self._limits.hover_update_interval)
        self._graph_throttle = ThrottledUpdater(self._limits.graph_update_interval)
        self._resource_throttle = ThrottledUpdater(self._limits.resource_sample_interval)
        
        # Frame rate limiter
        self._frame_times: Dict[str, float] = {}
        self._frame_interval_ms = 1000.0 / self._limits.max_redraws_per_second
        self._lock = threading.RLock()
        
        # Registered widgets that should be notified of mode changes
        self._registered_widgets: WeakSet = WeakSet()
        
        # Training state
        self._is_training = False
        self._training_intensity = 0.0  # 0.0 = light, 1.0 = heavy
        
        # Debounce timer for mode transitions
        self._mode_transition_timer: Optional[QTimer] = None
    
    @property
    def mode(self) -> PerformanceMode:
        """Current performance mode."""
        return self._mode
    
    @property
    def limits(self) -> PerformanceLimits:
        """Current performance limits."""
        return self._limits
    
    @property
    def is_training(self) -> bool:
        """Whether training is currently active."""
        return self._is_training
    
    def set_mode(self, mode: PerformanceMode) -> None:
        """Set the performance mode.
        
        Args:
            mode: New performance mode
        """
        if mode == self._mode:
            return
        
        old_mode = self._mode
        self._mode = mode
        self._limits = PERFORMANCE_LIMITS[mode]
        
        # Update throttle intervals
        self._hover_throttle.set_interval(self._limits.hover_update_interval)
        self._graph_throttle.set_interval(self._limits.graph_update_interval)
        self._resource_throttle.set_interval(self._limits.resource_sample_interval)
        self._frame_interval_ms = 1000.0 / self._limits.max_redraws_per_second
        
        # Emit signals
        self.mode_changed.emit(mode)
        self.limits_changed.emit(self._limits)
    
    def enter_training_mode(self, intensity: float = 0.5) -> None:
        """Enter training mode with reduced UI updates.
        
        Args:
            intensity: Training intensity 0.0-1.0 (higher = more resources for training)
        """
        self._is_training = True
        self._training_intensity = max(0.0, min(1.0, intensity))
        
        # Choose mode based on intensity
        if self._training_intensity >= 0.8:
            self.set_mode(PerformanceMode.MINIMAL)
        else:
            self.set_mode(PerformanceMode.TRAINING)
    
    def exit_training_mode(self) -> None:
        """Exit training mode and restore normal UI performance."""
        self._is_training = False
        self._training_intensity = 0.0
        
        # Debounce the transition to avoid jarring changes
        if self._mode_transition_timer is None:
            self._mode_transition_timer = QTimer(self)
            self._mode_transition_timer.setSingleShot(True)
            self._mode_transition_timer.timeout.connect(self._delayed_restore_normal)
        
        # Small delay before restoring normal mode (500ms)
        self._mode_transition_timer.start(500)
    
    def _delayed_restore_normal(self) -> None:
        """Restore normal mode after debounce delay."""
        if not self._is_training:
            self.set_mode(PerformanceMode.NORMAL)
    
    def should_update_hover(self, key: str = "default") -> bool:
        """Check if a hover update should proceed (throttled).
        
        Args:
            key: Unique identifier for the update source
            
        Returns:
            True if update should proceed
        """
        return self._hover_throttle.should_update(key)
    
    def should_update_graph(self, key: str = "default") -> bool:
        """Check if a graph update should proceed (throttled).
        
        Args:
            key: Unique identifier for the update source
            
        Returns:
            True if update should proceed
        """
        return self._graph_throttle.should_update(key)
    
    def should_update_resources(self, key: str = "default") -> bool:
        """Check if a resource monitor update should proceed (throttled).
        
        Args:
            key: Unique identifier for the update source
            
        Returns:
            True if update should proceed
        """
        return self._resource_throttle.should_update(key)
    
    def should_redraw(self, widget_id: str = "default") -> bool:
        """Check if a redraw should proceed based on frame rate limit.
        
        Args:
            widget_id: Unique identifier for the widget
            
        Returns:
            True if redraw should proceed
        """
        current_time = time.perf_counter() * 1000
        
        with self._lock:
            last_frame = self._frame_times.get(widget_id, 0)
            
            if current_time - last_frame >= self._frame_interval_ms:
                self._frame_times[widget_id] = current_time
                return True
            return False
    
    def register_widget(self, widget: QObject) -> None:
        """Register a widget to receive mode change notifications.
        
        Args:
            widget: Widget to register (must have on_performance_mode_changed method)
        """
        if hasattr(widget, 'on_performance_mode_changed'):
            self._registered_widgets.add(widget)
    
    def unregister_widget(self, widget: QObject) -> None:
        """Unregister a widget from mode change notifications.
        
        Args:
            widget: Widget to unregister
        """
        self._registered_widgets.discard(widget)


# Global singleton instance
_global_performance_manager: Optional[PerformanceManager] = None
_global_lock = threading.Lock()


def get_performance_manager() -> PerformanceManager:
    """Get or create the global performance manager instance.
    
    Returns:
        The global PerformanceManager instance
    """
    global _global_performance_manager
    
    if _global_performance_manager is not None:
        return _global_performance_manager
    
    with _global_lock:
        if _global_performance_manager is None:
            _global_performance_manager = PerformanceManager()
        return _global_performance_manager


def set_performance_manager(manager: Optional[PerformanceManager]) -> None:
    """Set the global performance manager instance.
    
    Args:
        manager: PerformanceManager instance or None to clear
    """
    global _global_performance_manager
    with _global_lock:
        _global_performance_manager = manager
