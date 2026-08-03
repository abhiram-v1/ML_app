from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from .config_manager import default_config_dir


@dataclass
class DatasetRef:
    dataset_id: str
    name: str
    source_path: Path
    dataframe: Optional[pd.DataFrame] = None
    target_column: Optional[str] = None
    problem_type: Optional[str] = None
    problem_source: str = "manual"
    analysis_warning: Optional[str] = None
    intent_label: Optional[str] = None
    archived: bool = False

    @property
    def shape_text(self) -> str:
        if self.dataframe is None:
            return "not loaded"
        rows, cols = self.dataframe.shape
        return f"{rows} rows × {cols} cols"


class DatasetManager:
    """In-memory store for imported datasets with persistence."""

    def __init__(self, config_dir: Optional[Path] = None) -> None:
        self._datasets: Dict[str, DatasetRef] = {}
        self.config_dir = config_dir or default_config_dir()
        self.datasets_file = self.config_dir / "datasets.json"
        # Deferred: call initialize() after the UI is shown to avoid
        # blocking the main thread with pd.read_csv/json/excel on startup.

    def initialize(self) -> None:
        """Load saved datasets from disk. Called via QTimer.singleShot after UI appears."""
        self._load_saved_datasets()

    def _load_saved_datasets(self) -> None:
        """Load saved dataset metadata without reading dataframe contents."""
        if not self.datasets_file.exists():
            return
        
        try:
            with open(self.datasets_file, "r") as f:
                saved_data = json.load(f)
            
            for dataset_info in saved_data.get("datasets", []):
                source_path = Path(dataset_info["source_path"])
                
                # Check if file still exists
                if not source_path.exists():
                    continue
                
                if source_path.suffix.lower() not in {".csv", ".json", ".xls", ".xlsx"}:
                    continue

                ref = DatasetRef(
                    dataset_id=dataset_info["dataset_id"],
                    name=dataset_info.get("name", source_path.stem),
                    source_path=source_path,
                    dataframe=None,
                    target_column=dataset_info.get("target_column"),
                    problem_type=dataset_info.get("problem_type"),
                    problem_source=dataset_info.get("problem_source", "manual"),
                    analysis_warning=dataset_info.get("analysis_warning"),
                    intent_label=dataset_info.get("intent_label"),
                    archived=dataset_info.get("archived", False),
                )
                self._datasets[ref.dataset_id] = ref
        except (json.JSONDecodeError, OSError, KeyError):
            # If loading fails, start with empty datasets
            pass

    def _save_datasets_metadata(self) -> None:
        """Save dataset metadata to disk (not the actual dataframes)."""
        if not self.config_dir.exists():
            try:
                self.config_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                return
        
        datasets_info = []
        for dataset_id, ref in self._datasets.items():
            datasets_info.append({
                "dataset_id": dataset_id,
                "name": ref.name,
                "source_path": str(ref.source_path),
                "target_column": ref.target_column,
                "problem_type": ref.problem_type,
                "problem_source": ref.problem_source,
                "analysis_warning": ref.analysis_warning,
                "intent_label": getattr(ref, "intent_label", None),
                "archived": getattr(ref, "archived", False),
            })
        
        try:
            with open(self.datasets_file, "w") as f:
                json.dump({"datasets": datasets_info}, f, indent=2)
        except OSError:
            pass

    def load_dataset(self, file_path: Path) -> DatasetRef:
        dataset_id = uuid.uuid4().hex
        df = self._load_dataframe(file_path)

        # No auto-detection of target or problem type
        target_column = None
        problem_type = None
        analysis_warning = None
        
        ref = DatasetRef(
            dataset_id=dataset_id,
            name=file_path.stem,
            source_path=file_path,
            dataframe=df,
            target_column=target_column,
            problem_type=problem_type,
            problem_source="manual",
            analysis_warning=analysis_warning,
            intent_label=None,
        )
        self._datasets[dataset_id] = ref
        self._save_datasets_metadata()
        return ref

    def _load_dataframe(self, source_path: Path) -> pd.DataFrame:
        suffix = source_path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(source_path)
        if suffix in {".json"}:
            return pd.read_json(source_path)
        if suffix in {".xls", ".xlsx"}:
            return pd.read_excel(source_path)
        raise ValueError(f"Unsupported dataset type: {suffix}")

    def _ensure_loaded(self, ref: DatasetRef) -> DatasetRef:
        if ref.dataframe is None:
            ref.dataframe = self._load_dataframe(ref.source_path)
        return ref

    def set_dataset_intent(self, dataset_id: str, intent_label: Optional[str]) -> bool:
        """Set the user intent label for a dataset (e.g., DL, ML, Text)."""
        ref = self._datasets.get(dataset_id)
        if not ref:
            return False
        ref.intent_label = intent_label or None
        self._save_datasets_metadata()
        return True

    def list_datasets(self, include_archived: bool = False) -> List[DatasetRef]:
        """List active datasets."""
        if include_archived:
            return list(self._datasets.values())
        return [d for d in self._datasets.values() if not getattr(d, 'archived', False)]

    def list_archived_datasets(self) -> List[DatasetRef]:
        """List archived datasets."""
        return [d for d in self._datasets.values() if getattr(d, 'archived', False)]
    
    def archive_dataset(self, dataset_id: str) -> None:
        """Archive a dataset."""
        if dataset_id in self._datasets:
            self._datasets[dataset_id].archived = True
            self._save_datasets_metadata()

    def restore_dataset(self, dataset_id: str) -> None:
        """Restore an archived dataset."""
        if dataset_id in self._datasets:
            self._datasets[dataset_id].archived = False
            self._save_datasets_metadata()

    def get_dataset(self, dataset_id: str) -> Optional[DatasetRef]:
        ref = self._datasets.get(dataset_id)
        if ref is None:
            return None
        try:
            return self._ensure_loaded(ref)
        except Exception:
            return None
    
    def remove_dataset(self, dataset_id: str) -> None:
        """Remove a dataset from the manager."""
        if dataset_id in self._datasets:
            del self._datasets[dataset_id]
            self._save_datasets_metadata()

    def set_target_column(self, dataset_id: str, column_name: str) -> None:
        ref = self.get_dataset(dataset_id)
        if ref is None:
            raise ValueError("Dataset not found")
        if column_name not in ref.dataframe.columns:
            raise ValueError(f"Column '{column_name}' not in dataset")
        ref.target_column = column_name
        self._save_datasets_metadata()

    def set_problem_type(self, dataset_id: str, problem_type: Optional[str], source: str = "manual") -> None:
        ref = self.get_dataset(dataset_id)
        if ref is None:
            raise ValueError("Dataset not found")
        ref.problem_type = problem_type
        ref.problem_source = source
        self._save_datasets_metadata()

    def analyze_problem_type(self, dataset_id: str) -> tuple[Optional[str], Optional[str]]:
        """
        Analyze and detect the problem type (classification vs regression) for a dataset.
        This is now purely manual/helper and not called automatically.
        """
        ref = self.get_dataset(dataset_id)
        if ref is None or not ref.target_column:
            warning = "Please select a target column."
            return None, warning
        
        if ref.target_column not in ref.dataframe.columns:
            warning = f"Target column '{ref.target_column}' not found in dataset."
            return None, warning
        
        series = ref.dataframe[ref.target_column]
        unique_values = series.dropna().nunique()
        
        if unique_values <= 1:
            warning = "Target column contains a single unique value."
            return None, warning

        # Simple heuristics only
        warning: Optional[str] = None
        inferred: Optional[str]
        if pd.api.types.is_numeric_dtype(series):
            unique_ratio = unique_values / max(len(series.dropna()), 1)
            if unique_values <= 12 or unique_ratio < 0.08:
                inferred = "classification"
                if 0.05 <= unique_ratio < 0.08:
                    warning = "Numeric target has limited distinct values; classification assumed."
            else:
                inferred = "regression"
                if unique_ratio < 0.2:
                    warning = "Numeric target is moderately discrete; confirm regression is intended."
        else:
            inferred = "classification"

        ref.problem_type = inferred
        ref.problem_source = "auto"  # Still marked as auto since it was inferred
        ref.analysis_warning = warning
        self._save_datasets_metadata()
        return inferred, warning
    
    def get_target_candidates(self, dataset_id: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Get a list of potential target candidates for a dataset.
        Now returns simple candidates based on column names/types.
        """
        ref = self.get_dataset(dataset_id)
        if not ref:
            return []
        
        # Simple heuristic: columns with 'target', 'label', 'class', 'y' in name
        candidates = []
        df = ref.dataframe
        
        for col in df.columns:
            score = 0.0
            col_lower = str(col).lower()
            if col_lower in ('target', 'label', 'class', 'y', 'outcome'):
                score = 0.9
            elif any(x in col_lower for x in ('target', 'label', 'class', 'outcome')):
                score = 0.7
            
            # Last column is often target
            if col == df.columns[-1]:
                score = max(score, 0.5)
                
            if score > 0:
                candidates.append({
                    "column_name": col,
                    "confidence": score,
                    "problem_type": "unknown",
                    "reasons": ["Name match" if score > 0.6 else "Position"],
                })
                
        return sorted(candidates, key=lambda x: x["confidence"], reverse=True)[:top_n]

    def save_dataframe(self, dataframe: pd.DataFrame, name: str, target_column: Optional[str] = None) -> DatasetRef:
        """Save a dataframe directly to the dataset manager (creates a temporary CSV file)."""
        # Ensure config directory exists
        if not self.config_dir.exists():
            try:
                self.config_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                raise ValueError("Cannot create dataset storage directory")
        
        # Create a unique filename
        dataset_id = uuid.uuid4().hex
        # Sanitize name for filename
        safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()[:50]
        if not safe_name:
            safe_name = "saved_dataset"
        filename = f"{safe_name}_{dataset_id[:8]}.csv"
        file_path = self.config_dir / filename
        
        # Save dataframe to CSV
        try:
            dataframe.to_csv(file_path, index=False)
        except OSError as e:
            raise ValueError(f"Cannot save dataset: {e}")
        
        # Create DatasetRef
        ref = DatasetRef(
            dataset_id=dataset_id,
            name=name,
            source_path=file_path,
            dataframe=dataframe.copy(),
            target_column=target_column,
            problem_type=None,
            analysis_warning=None,
        )
        
        self._datasets[dataset_id] = ref
        self._save_datasets_metadata()
        return ref


