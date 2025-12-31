import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

class ConfigManager:
    def __init__(self) -> None:
        self.config_dir = Path.home() / ".aurora_ml"
        self.config_file = self.config_dir / "config.json"
        self._config: Dict[str, Any] = {}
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

    def get_autosave_enabled(self) -> bool:
        """Get whether autosave is enabled."""
        return self._config.get("autosave_enabled", False)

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