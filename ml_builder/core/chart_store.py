"""Persistent storage for saved charts (plot_spec)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class SavedChartMeta:
    chart_id: str
    name: str
    plot_type: str
    created_at: str
    path: Path


class ChartStore:
    """Store and retrieve saved chart plot_specs on disk."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _chart_dir(self, chart_id: str) -> Path:
        return self.base_dir / chart_id

    def _spec_path(self, chart_id: str) -> Path:
        return self.base_dir / chart_id / "spec.json"

    def _meta_path(self, chart_id: str) -> Path:
        return self.base_dir / chart_id / "metadata.json"

    def save_chart(self, name: str, plot_spec: Dict[str, Any]) -> SavedChartMeta:
        """Save a chart by plot_spec; returns metadata."""
        chart_id = uuid.uuid4().hex
        chart_dir = self._chart_dir(chart_id)
        chart_dir.mkdir(parents=True, exist_ok=True)
        created_at = datetime.now(timezone.utc).isoformat()
        plot_type = str(plot_spec.get("plot_type", ""))

        with self._spec_path(chart_id).open("w", encoding="utf-8") as fh:
            json.dump(plot_spec, fh, indent=2)

        meta = {
            "chart_id": chart_id,
            "name": name,
            "plot_type": plot_type,
            "created_at": created_at,
        }
        with self._meta_path(chart_id).open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        return SavedChartMeta(
            chart_id=chart_id,
            name=name,
            plot_type=plot_type,
            created_at=created_at,
            path=chart_dir,
        )

    def list_charts(self) -> List[SavedChartMeta]:
        """List all saved charts, newest first."""
        metas: List[SavedChartMeta] = []
        if not self.base_dir.exists():
            return metas
        for item in sorted(
            self.base_dir.iterdir(),
            key=lambda p: p.stat().st_mtime if p.is_dir() else 0,
            reverse=True,
        ):
            if not item.is_dir():
                continue
            meta_file = item / "metadata.json"
            if not meta_file.exists():
                continue
            try:
                with meta_file.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                metas.append(
                    SavedChartMeta(
                        chart_id=data["chart_id"],
                        name=data["name"],
                        plot_type=data.get("plot_type", ""),
                        created_at=data.get("created_at", ""),
                        path=item,
                    )
                )
            except (json.JSONDecodeError, KeyError):
                continue
        return metas

    def get_plot_spec(self, chart_id: str) -> Dict[str, Any]:
        """Load full plot_spec for a chart. Raises if not found."""
        spec_path = self._spec_path(chart_id)
        if not spec_path.exists():
            raise FileNotFoundError(f"Chart not found: {chart_id}")
        with spec_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def delete_chart(self, chart_id: str) -> None:
        """Permanently delete a saved chart."""
        chart_dir = self._chart_dir(chart_id)
        if not chart_dir.exists():
            return
        for f in chart_dir.iterdir():
            f.unlink()
        chart_dir.rmdir()
