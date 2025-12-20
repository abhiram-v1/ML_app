from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from PySide6.QtWidgets import QFileDialog, QWidget


def select_dataset_file(parent: QWidget) -> Path | None:
    filters: Iterable[Tuple[str, str]] = [
        ("CSV Files (*.csv)", "*.csv"),
        ("Excel Files (*.xls *.xlsx)", "*.xls *.xlsx"),
        ("JSON Files (*.json)", "*.json"),
    ]
    filter_str = ";;".join(label for label, _ in filters)
    path, _ = QFileDialog.getOpenFileName(parent, "Import Dataset", "", filter_str)
    if not path:
        return None
    return Path(path)

