import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

_global_config_manager: Optional["ConfigManager"] = None


def _windows_data_dir(environment_variable: str, fallback: str) -> Path:
    value = os.environ.get(environment_variable)
    return Path(value) if value else Path.home() / fallback


def default_config_dir() -> Path:
    configured = os.environ.get("ML_BUILDER_CONFIG_DIR")
    return Path(configured) if configured else _windows_data_dir("APPDATA", "AppData/Roaming") / "Mielin"


def default_data_dir() -> Path:
    configured = os.environ.get("ML_BUILDER_DATA_DIR")
    return Path(configured) if configured else _windows_data_dir("LOCALAPPDATA", "AppData/Local") / "Mielin" / "Data"


def default_cache_dir() -> Path:
    configured = os.environ.get("ML_BUILDER_CACHE_DIR")
    return Path(configured) if configured else _windows_data_dir("LOCALAPPDATA", "AppData/Local") / "Mielin" / "Cache"


def set_global_config_manager(cm: "ConfigManager") -> None:
    """Set the app-wide config manager (called from MainWindow)."""
    global _global_config_manager
    _global_config_manager = cm


def get_global_config_manager() -> Optional["ConfigManager"]:
    """Return the app-wide config manager for use in pipeline etc."""
    return _global_config_manager


class ConfigManager:
    def __init__(self) -> None:
        self.config_dir = default_config_dir()
        self.config_file = self.config_dir / "config.json"
        self.data_dir = default_data_dir()
        self.cache_dir = default_cache_dir()
        
        # Ensure directories exist
        for d in [self.config_dir, self.data_dir, self.cache_dir]:
            d.mkdir(parents=True, exist_ok=True)
            
        self._config: Dict[str, Any] = {}
        self._last_compute_device: Optional[str] = None  # runtime only; not persisted
        self._load_config()

    def _load_config(self) -> None:
        """Load configuration from disk."""
        if not self.config_file.exists():
            self._config = {}
            return

        try:
            with open(self.config_file, "r") as f:
                self._config = json.load(f)
        except (json.JSONDecodeError, OSError):
            self._config = {}

    def _save_config(self) -> None:
        """Save configuration to disk."""
        if not self.config_dir.exists():
            try:
                self.config_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                return

        try:
            with open(self.config_file, "w") as f:
                json.dump(self._config, f, indent=2)
        except OSError:
            pass

    def get_last_opened_project(self) -> Optional[str]:
        """Get the path of the last opened project."""
        return self._config.get("last_opened_project")

    def set_last_opened_project(self, path: str) -> None:
        """Set the path of the last opened project."""
        self._config["last_opened_project"] = str(path)
        self._save_config()

    def clear_last_opened_project(self) -> None:
        """Clear the last opened project setting."""
        if "last_opened_project" in self._config:
            del self._config["last_opened_project"]
            self._save_config()

    def get_recent_projects(self) -> list:
        """Return list of recent project paths (most recent first, max 10)."""
        return self._config.get("recent_projects", [])

    def add_recent_project(self, path: str) -> None:
        """Add a project path to the recent list, deduplicating and capping at 10."""
        recents = self._config.get("recent_projects", [])
        path = str(path)
        if path in recents:
            recents.remove(path)
        recents.insert(0, path)
        self._config["recent_projects"] = recents[:10]
        self._save_config()

    def get_autosave_enabled(self) -> bool:
        """Get whether autosave is enabled (default True so ML pipeline is saved automatically)."""
        return self._config.get("autosave_enabled", True)

    def set_autosave_enabled(self, enabled: bool) -> None:
        """Set whether autosave is enabled."""
        self._config["autosave_enabled"] = enabled
        self._save_config()

    def get_autosave_interval(self) -> int:
        """Get autosave interval in seconds."""
        return self._config.get("autosave_interval", 300)  # Default 5 minutes

    def set_autosave_interval(self, interval: int) -> None:
        """Set autosave interval in seconds."""
        self._config["autosave_interval"] = max(30, min(3600, interval))  # Clamp between 30s and 1h
        self._save_config()
    
    def get_recent_nodes(self) -> list:
        """Get recently used node type names, most recent first."""
        recents = self._config.get("recent_nodes", [])
        return list(recents) if isinstance(recents, list) else []

    def add_recent_node(self, type_name: str, max_items: int = 8) -> None:
        """Record a node type as recently used (for the palette's Recent section)."""
        recents = [t for t in self.get_recent_nodes() if t != type_name]
        recents.insert(0, type_name)
        self._config["recent_nodes"] = recents[:max_items]
        self._save_config()

    def get_theme(self) -> str:
        """Get the current theme name."""
        return self._config.get("theme", "dark")
    
    def set_theme(self, theme_name: str) -> None:
        """Set the current theme name."""
        self._config["theme"] = theme_name
        self._save_config()

    def get_font_size(self) -> int:
        """Get the global font size."""
        return self._config.get("font_size", 12)  # Default 12px

    def set_font_size(self, size: int) -> None:
        """Set the global font size."""
        self._config["font_size"] = max(8, min(24, size))  # Clamp between 8px and 24px
        self._save_config()

    def get_node_style(self) -> str:
        """Get the current node style ('modern' or 'classic')."""
        return self._config.get("node_style", "modern")

    def set_node_style(self, style: str) -> None:
        """Set the node style."""
        self._config["node_style"] = style
        self._save_config()

    # --- GPU state (CUDA / PyTorch) ---

    def get_gpu_detected(self) -> bool:
        """Whether a CUDA GPU was detected during last scan."""
        return self._config.get("gpu_detected", False)

    def set_gpu_detected(self, detected: bool) -> None:
        """Set GPU detected state."""
        self._config["gpu_detected"] = bool(detected)
        self._save_config()

    def get_use_gpu(self) -> bool:
        """Whether to use GPU for DL training when available."""
        return self._config.get("use_gpu", False)

    def set_use_gpu(self, use: bool) -> None:
        """Set use-GPU-for-training flag."""
        self._config["use_gpu"] = bool(use)
        self._save_config()

    def get_gpu_device_name(self) -> str:
        """Name of detected GPU (e.g. from torch.cuda.get_device_name(0))."""
        return self._config.get("gpu_device_name", "") or ""

    def set_gpu_device_name(self, name: str) -> None:
        """Set GPU device name."""
        self._config["gpu_device_name"] = str(name) if name else ""
        self._save_config()

    # --- Power profile (default / minimum / maximum) ---

    POWER_DEFAULT = "default"
    POWER_MINIMUM = "minimum"
    POWER_MAXIMUM = "maximum"

    def get_power_profile(self) -> str:
        """Current power profile: default, minimum, or maximum."""
        v = self._config.get("power_profile", self.POWER_DEFAULT)
        if v not in (self.POWER_DEFAULT, self.POWER_MINIMUM, self.POWER_MAXIMUM):
            return self.POWER_DEFAULT
        return v

    def set_power_profile(self, profile: str) -> None:
        """Set power profile. Persists to config."""
        if profile not in (self.POWER_DEFAULT, self.POWER_MINIMUM, self.POWER_MAXIMUM):
            profile = self.POWER_DEFAULT
        self._config["power_profile"] = profile
        self._save_config()

    # --- Last compute device (runtime: cuda / cpu during DL training) ---

    def get_last_compute_device(self) -> Optional[str]:
        """Last device used for DL training: 'cuda', 'cpu', or None."""
        return self._last_compute_device

    def set_last_compute_device(self, device: Optional[str]) -> None:
        """Set last compute device (used for accurate status display). Not persisted."""
        if device in ("cuda", "cpu", None):
            self._last_compute_device = device

    # --- Resource monitoring toggles (CPU / GPU / VRAM / RAM) ---

    def get_monitor_cpu(self) -> bool:
        return self._config.get("monitor_cpu", True)

    def set_monitor_cpu(self, value: bool) -> None:
        self._config["monitor_cpu"] = bool(value)
        self._save_config()

    def get_monitor_gpu(self) -> bool:
        return self._config.get("monitor_gpu", True)

    def set_monitor_gpu(self, value: bool) -> None:
        self._config["monitor_gpu"] = bool(value)
        self._save_config()

    def get_monitor_vram(self) -> bool:
        return self._config.get("monitor_vram", True)

    def set_monitor_vram(self, value: bool) -> None:
        self._config["monitor_vram"] = bool(value)
        self._save_config()

    def get_monitor_ram(self) -> bool:
        return self._config.get("monitor_ram", True)

    def set_monitor_ram(self, value: bool) -> None:
        self._config["monitor_ram"] = bool(value)
        self._save_config()

    # --- Human-in-the-loop training toggles ---

    def get_realtime_training_adjustments(self) -> bool:
        """Whether live mid-training hyperparameter updates are enabled (default: False)."""
        return self._config.get("realtime_training_adjustments", False)

    def set_realtime_training_adjustments(self, value: bool) -> None:
        self._config["realtime_training_adjustments"] = bool(value)
        self._save_config()

    def get_realtime_training_graphs(self) -> bool:
        """Whether real-time training graphs are enabled (default: False).

        Note: Training remains headless; this only affects whether the UI auto-updates/auto-shows graphs.
        """
        return self._config.get("realtime_training_graphs", False)

    def set_realtime_training_graphs(self, value: bool) -> None:
        self._config["realtime_training_graphs"] = bool(value)
        self._save_config()

    # --- Canvas & graph settings ---

    def get_canvas_show_grid(self) -> bool:
        """Whether to draw grid lines on the node canvas (default: True)."""
        return self._config.get("canvas_show_grid", True)

    def set_canvas_show_grid(self, value: bool) -> None:
        self._config["canvas_show_grid"] = bool(value)
        self._save_config()

    def get_canvas_snap_to_grid(self) -> bool:
        """Whether nodes snap to the grid when dragged (default: False)."""
        return self._config.get("canvas_snap_to_grid", False)

    def set_canvas_snap_to_grid(self, value: bool) -> None:
        self._config["canvas_snap_to_grid"] = bool(value)
        self._save_config()

    def get_canvas_antialiasing(self) -> bool:
        """Whether antialiasing is enabled on the canvas (default: True)."""
        return self._config.get("canvas_antialiasing", True)

    def set_canvas_antialiasing(self, value: bool) -> None:
        self._config["canvas_antialiasing"] = bool(value)
        self._save_config()

    def get_canvas_navigator_enabled(self) -> bool:
        """Whether the canvas navigator is available (default: True)."""
        return self._config.get("canvas_navigator_enabled", True)

    def set_canvas_navigator_enabled(self, value: bool) -> None:
        self._config["canvas_navigator_enabled"] = bool(value)
        self._save_config()

    def get_canvas_navigator_persistent(self) -> bool:
        """Whether the navigator remains visible when the canvas is idle."""
        return self._config.get("canvas_navigator_persistent", False)

    def set_canvas_navigator_persistent(self, value: bool) -> None:
        self._config["canvas_navigator_persistent"] = bool(value)
        self._save_config()

    def get_canvas_navigator_width(self) -> int:
        """Navigator width in device-independent pixels."""
        value = self._config.get("canvas_navigator_width", 220)
        try:
            return max(160, min(360, int(value)))
        except (TypeError, ValueError):
            return 220

    def set_canvas_navigator_width(self, value: int) -> None:
        self._config["canvas_navigator_width"] = max(160, min(360, int(value)))
        self._save_config()

    def get_canvas_navigator_hide_delay(self) -> int:
        """Idle delay in seconds before the navigator fades (default: 3)."""
        value = self._config.get("canvas_navigator_hide_delay", 3)
        try:
            return max(1, min(10, int(value)))
        except (TypeError, ValueError):
            return 3

    def set_canvas_navigator_hide_delay(self, value: int) -> None:
        self._config["canvas_navigator_hide_delay"] = max(1, min(10, int(value)))
        self._save_config()

    def get_connection_style(self) -> str:
        """Connection line style: 'bezier', 'straight', or 'step' (default: 'bezier')."""
        v = self._config.get("connection_style", "bezier")
        return v if v in ("bezier", "straight", "step") else "bezier"

    def set_connection_style(self, style: str) -> None:
        if style not in ("bezier", "straight", "step"):
            style = "bezier"
        self._config["connection_style"] = style
        self._save_config()

    # --- Workflow & data settings ---

    def get_startup_behavior(self) -> str:
        """What to do on startup: 'last_project', 'new_project', or 'blank' (default: 'last_project')."""
        v = self._config.get("startup_behavior", "last_project")
        return v if v in ("last_project", "new_project", "blank") else "last_project"

    def set_startup_behavior(self, behavior: str) -> None:
        if behavior not in ("last_project", "new_project", "blank"):
            behavior = "last_project"
        self._config["startup_behavior"] = behavior
        self._save_config()

    def get_max_preview_rows(self) -> int:
        """Maximum rows to load in the Data Inspector preview (default: 1000)."""
        return max(100, min(10000, self._config.get("max_preview_rows", 1000)))

    def set_max_preview_rows(self, value: int) -> None:
        self._config["max_preview_rows"] = max(100, min(10000, int(value)))
        self._save_config()

    # --- Reset ---

    def reset_to_defaults(self) -> None:
        """Clear all persisted settings, reverting every value to its coded default."""
        self._config = {}
        self._save_config()
