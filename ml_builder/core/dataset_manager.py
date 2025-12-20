from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class DatasetRef:
    dataset_id: str
    name: str
    source_path: Path
    dataframe: pd.DataFrame
    target_column: Optional[str] = None
    problem_type: Optional[str] = None
    problem_source: str = "auto"
    analysis_warning: Optional[str] = None

    @property
    def shape_text(self) -> str:
        rows, cols = self.dataframe.shape
        return f"{rows} rows × {cols} cols"


class DatasetManager:
    """In-memory store for imported datasets with persistence."""

    def __init__(self, config_dir: Optional[Path] = None) -> None:
        self._datasets: Dict[str, DatasetRef] = {}
        self.config_dir = config_dir or Path.home() / ".aurora_ml"
        self.datasets_file = self.config_dir / "datasets.json"
        self._load_saved_datasets()

    def _load_saved_datasets(self) -> None:
        """Load saved dataset metadata and reload dataframes."""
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
                
                try:
                    # Reload the dataframe
                    suffix = source_path.suffix.lower()
                    if suffix == ".csv":
                        df = pd.read_csv(source_path)
                    elif suffix in {".json"}:
                        df = pd.read_json(source_path)
                    elif suffix in {".xls", ".xlsx"}:
                        df = pd.read_excel(source_path)
                    else:
                        continue
                    
                    # Create DatasetRef with saved metadata
                    ref = DatasetRef(
                        dataset_id=dataset_info["dataset_id"],
                        name=dataset_info.get("name", source_path.stem),
                        source_path=source_path,
                        dataframe=df,
                        target_column=dataset_info.get("target_column"),
                        problem_type=dataset_info.get("problem_type"),
                        problem_source=dataset_info.get("problem_source", "auto"),
                        analysis_warning=dataset_info.get("analysis_warning"),
                    )
                    self._datasets[ref.dataset_id] = ref
                except Exception:  # noqa: BLE001
                    # Skip datasets that can't be loaded
                    continue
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
            })
        
        try:
            with open(self.datasets_file, "w") as f:
                json.dump({"datasets": datasets_info}, f, indent=2)
        except OSError:
            pass

    def load_dataset(self, file_path: Path) -> DatasetRef:
        dataset_id = uuid.uuid4().hex
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(file_path)
        elif suffix in {".json"}:
            df = pd.read_json(file_path)
        elif suffix in {".xls", ".xlsx"}:
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported dataset type: {suffix}")

        default_target = df.columns[-1] if len(df.columns) else None
        ref = DatasetRef(
            dataset_id=dataset_id,
            name=file_path.stem,
            source_path=file_path,
            dataframe=df,
            target_column=default_target,
            problem_type=None,
            analysis_warning=None,
        )
        self._datasets[dataset_id] = ref
        self._save_datasets_metadata()
        return ref

    def list_datasets(self) -> List[DatasetRef]:
        return list(self._datasets.values())

    def get_dataset(self, dataset_id: str) -> Optional[DatasetRef]:
        return self._datasets.get(dataset_id)
    
    def remove_dataset(self, dataset_id: str) -> None:
        """Remove a dataset from the manager."""
        if dataset_id in self._datasets:
            del self._datasets[dataset_id]
            self._save_datasets_metadata()

    def set_target_column(self, dataset_id: str, column_name: str) -> None:
        ref = self._datasets.get(dataset_id)
        if ref is None:
            raise ValueError("Dataset not found")
        if column_name not in ref.dataframe.columns:
            raise ValueError(f"Column '{column_name}' not in dataset")
        ref.target_column = column_name
        self._save_datasets_metadata()

    def set_problem_type(self, dataset_id: str, problem_type: Optional[str], source: str = "manual") -> None:
        ref = self._datasets.get(dataset_id)
        if ref is None:
            raise ValueError("Dataset not found")
        ref.problem_type = problem_type
        ref.problem_source = source
        self._save_datasets_metadata()

    def analyze_problem_type(self, dataset_id: str) -> tuple[Optional[str], Optional[str]]:
        ref = self._datasets.get(dataset_id)
        if ref is None or not ref.target_column:
            warning = "Please select a target column."
            if ref:
                ref.analysis_warning = warning
            return None, warning
        series = ref.dataframe[ref.target_column]
        unique_values = series.dropna().nunique()
        if unique_values <= 1:
            warning = "Target column contains a single unique value."
            ref.problem_type = None
            ref.problem_source = "auto"
            ref.analysis_warning = warning
            return None, warning

        warning: Optional[str] = None
        inferred: Optional[str]
        if pd.api.types.is_numeric_dtype(series):
            unique_ratio = unique_values / max(len(series), 1)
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
        ref.problem_source = "auto"
        ref.analysis_warning = warning
        self._save_datasets_metadata()
        return inferred, warning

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
        default_target = target_column or (dataframe.columns[-1] if len(dataframe.columns) else None)
        ref = DatasetRef(
            dataset_id=dataset_id,
            name=name,
            source_path=file_path,
            dataframe=dataframe.copy(),
            target_column=default_target,
            problem_type=None,
            analysis_warning=None,
        )
        
        self._datasets[dataset_id] = ref
        self._save_datasets_metadata()
        return ref

