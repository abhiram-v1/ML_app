from __future__ import annotations

import json
import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

# Short abbreviations for algorithm names → readable model IDs
_ALGORITHM_ABBREV = {
    "RandomForest": "RF",
    "GradientBoosting": "GBM",
    "XGBoost": "XGB",
    "LightGBM": "LGB",
    "CatBoost": "CB",
    "LinearRegression": "LR",
    "LogisticRegression": "LOG",
    "DecisionTree": "DT",
    "SVM": "SVM",
    "AdaBoost": "ADA",
    "KNN": "KNN",
    "NaiveBayes": "NB",
    "KMeans": "KM",
}


@dataclass
class FeatureSpec:
    name: str
    kind: str
    dtype: str
    options: Optional[List[str]] = None


@dataclass
class SavedModelMeta:
    model_id: str
    name: str
    created_at: str
    algorithm: str
    problem_type: str
    dataset_id: Optional[str]
    dataset_name: str
    feature_schema: List[FeatureSpec]
    encoded_columns: List[str]
    path: Path
    archived: bool = False
    is_imported: bool = False  # True if model was imported from external file
    original_path: Optional[str] = None  # Original path for imported models
    framework: Optional[str] = None  # "sklearn", "keras", "onnx", "pytorch"


class ModelStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self._existing_ids: set = set()  # cached for collision checking
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _generate_model_id(self, algorithm: str) -> str:
        """Generate a short, readable model ID like 'XGB1226' or 'RF4381'.
        
        Uses algorithm abbreviation + 4 random digits. Falls back to
        first 3 uppercase chars of the algorithm name if no abbreviation exists.
        """
        # Get abbreviation (e.g. "XGBoost" → "XGB")
        abbrev = _ALGORITHM_ABBREV.get(algorithm)
        if not abbrev:
            # Handle NeuralNetwork_3L style names
            base = algorithm.split("_")[0] if "_" in algorithm else algorithm
            if base.startswith("NeuralNetwork"):
                abbrev = "NN"
            else:
                # Take uppercase letters, or first 3 chars
                uppers = "".join(c for c in base if c.isupper())
                abbrev = uppers[:3] if len(uppers) >= 2 else base[:3].upper()
        
        # Refresh existing IDs from disk
        if not self._existing_ids:
            try:
                self._existing_ids = {d.name for d in self.base_dir.iterdir() if d.is_dir()}
            except Exception:
                self._existing_ids = set()
        
        # Generate unique ID with 4 random digits
        for _ in range(100):  # safety limit
            suffix = f"{random.randint(1000, 9999)}"
            model_id = f"{abbrev}{suffix}"
            if model_id not in self._existing_ids:
                self._existing_ids.add(model_id)
                return model_id
        
        # Extremely unlikely fallback
        return f"{abbrev}{uuid.uuid4().hex[:6]}"

    def _meta_path(self, model_id: str) -> Path:
        return self.base_dir / model_id / "metadata.json"

    def _model_path(self, model_id: str) -> Path:
        return self.base_dir / model_id / "model.pkl"

    def list_models(self) -> List[SavedModelMeta]:
        metas: List[SavedModelMeta] = []
        for item in sorted(self.base_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            meta_file = item / "metadata.json"
            if not meta_file.exists():
                continue
            with meta_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            metas.append(
                SavedModelMeta(
                    model_id=data["model_id"],
                    name=data["name"],
                    created_at=data["created_at"],
                    algorithm=data["algorithm"],
                    problem_type=data["problem_type"],
                    dataset_id=data.get("dataset_id"),
                    dataset_name=data.get("dataset_name", ""),
                    feature_schema=[
                        FeatureSpec(
                            name=spec["name"],
                            kind=spec["kind"],
                            dtype=spec["dtype"],
                            options=spec.get("options"),
                        )
                        for spec in data.get("feature_schema", [])
                    ],
                    encoded_columns=data.get("encoded_columns", []),
                    path=item,
                    archived=data.get("archived", False),
                    is_imported=data.get("is_imported", False),
                    original_path=data.get("original_path"),
                    framework=data.get("framework"),
                )
            )
        return metas

    def list_active_models(self) -> List[SavedModelMeta]:
        """List only active (non-archived) models."""
        return [m for m in self.list_models() if not m.archived]

    def list_archived_models(self) -> List[SavedModelMeta]:
        """List only archived models."""
        return [m for m in self.list_models() if m.archived]

    def save_model(
        self,
        name: str,
        algorithm: str,
        problem_type: str,
        dataset_id: Optional[str],
        dataset_name: str,
        raw_schema: List[Dict[str, Any]],
        encoded_columns: List[str],
        estimator,
        preprocessors: List[Dict[str, Any]],
    ) -> SavedModelMeta:
        model_id = self._generate_model_id(algorithm)
        model_dir = self.base_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        created_at = datetime.now(timezone.utc).isoformat()

        # Persist estimator bundle
        bundle = {
            "estimator": estimator,
            "preprocessors": preprocessors,
            "encoded_columns": encoded_columns,
        }
        joblib.dump(bundle, self._model_path(model_id))

        feature_schema = raw_schema
        meta_data = {
            "model_id": model_id,
            "name": name,
            "created_at": created_at,
            "algorithm": algorithm,
            "problem_type": problem_type,
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "feature_schema": feature_schema,
            "encoded_columns": encoded_columns,
            "archived": False,
            "is_imported": False,
            "original_path": None,
            "framework": "sklearn",
        }
        with self._meta_path(model_id).open("w", encoding="utf-8") as fh:
            json.dump(meta_data, fh, indent=2)

        return SavedModelMeta(
            model_id=model_id,
            name=name,
            created_at=created_at,
            algorithm=algorithm,
            problem_type=problem_type,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            feature_schema=[
                FeatureSpec(
                    name=spec["name"],
                    kind=spec["kind"],
                    dtype=spec["dtype"],
                    options=spec.get("options"),
                )
                for spec in feature_schema
            ],
            encoded_columns=list(encoded_columns),
            path=model_dir,
            archived=False,
            is_imported=False,
            original_path=None,
            framework="sklearn",
        )

    def load_model_bundle(self, model_id: str) -> Dict[str, Any]:
        model_path = self._model_path(model_id)
        if not model_path.exists():
            raise FileNotFoundError(f"Saved model {model_id} not found")
        return joblib.load(model_path)

    def load_metadata(self, model_id: str) -> SavedModelMeta:
        meta_file = self._meta_path(model_id)
        with meta_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return SavedModelMeta(
            model_id=data["model_id"],
            name=data["name"],
            created_at=data["created_at"],
            algorithm=data["algorithm"],
            problem_type=data["problem_type"],
            dataset_id=data.get("dataset_id"),
            dataset_name=data.get("dataset_name", ""),
            feature_schema=[
                FeatureSpec(
                    name=spec["name"],
                    kind=spec["kind"],
                    dtype=spec["dtype"],
                    options=spec.get("options"),
                )
                for spec in data.get("feature_schema", [])
            ],
            encoded_columns=data.get("encoded_columns", []),
            path=meta_file.parent,
            archived=data.get("archived", False),
            is_imported=data.get("is_imported", False),
            original_path=data.get("original_path"),
            framework=data.get("framework"),
        )

    def rename_model(self, model_id: str, new_name: str) -> None:
        meta_file = self._meta_path(model_id)
        if not meta_file.exists():
            raise FileNotFoundError("Model metadata not found")
        with meta_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["name"] = new_name
        with meta_file.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    def delete_model(self, model_id: str) -> None:
        model_dir = self.base_dir / model_id
        if not model_dir.exists():
            return
        for path in model_dir.glob("**/*"):
            if path.is_file():
                path.unlink()
        for path in sorted(model_dir.glob("**/*"), reverse=True):
            if path.is_dir():
                path.rmdir()
        model_dir.rmdir()

        model_dir.rmdir()

    def archive_model(self, model_id: str) -> None:
        """Archive a model."""
        meta_file = self._meta_path(model_id)
        if not meta_file.exists():
            return
        with meta_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["archived"] = True
        with meta_file.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    def restore_model(self, model_id: str) -> None:
        """Restore an archived model."""
        meta_file = self._meta_path(model_id)
        if not meta_file.exists():
            return
        with meta_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["archived"] = False
        with meta_file.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    def import_external_model(
        self,
        name: str,
        estimator: Any,
        framework: str,
        problem_type: str,
        original_path: Path,
        feature_names: Optional[List[str]] = None,
        n_features: Optional[int] = None,
        save_to_store: bool = True,
    ) -> SavedModelMeta:
        """
        Import an external model into the model store.
        
        Args:
            name: Display name for the model
            estimator: The model object (or bundle)
            framework: Framework name ("sklearn", "keras", "onnx", "pytorch")
            problem_type: "classification", "regression", or "unknown"
            original_path: Original file path
            feature_names: List of feature names (if known)
            n_features: Number of features (if known)
            save_to_store: If True, save model to store directory
            
        Returns:
            SavedModelMeta for the imported model
        """
        model_id = self._generate_model_id(algorithm)
        model_dir = self.base_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        created_at = datetime.now(timezone.utc).isoformat()
        
        # Build feature schema from feature names
        feature_schema: List[Dict[str, Any]] = []
        if feature_names:
            for feat_name in feature_names:
                feature_schema.append({
                    "name": feat_name,
                    "kind": "numeric",  # Default, we don't know actual types
                    "dtype": "float64",
                })
        elif n_features:
            for i in range(n_features):
                feature_schema.append({
                    "name": f"feature_{i}",
                    "kind": "numeric",
                    "dtype": "float64",
                })
        
        # Determine algorithm name from model type
        algorithm = type(estimator).__name__
        if isinstance(estimator, dict) and 'estimator' in estimator:
            algorithm = type(estimator['estimator']).__name__
        
        # Save model bundle if requested
        if save_to_store:
            bundle = {
                "estimator": estimator,
                "preprocessors": [],
                "encoded_columns": [],
                "is_imported": True,
                "framework": framework,
            }
            joblib.dump(bundle, self._model_path(model_id))
        
        # Save metadata
        meta_data = {
            "model_id": model_id,
            "name": name,
            "created_at": created_at,
            "algorithm": algorithm,
            "problem_type": problem_type,
            "dataset_id": None,
            "dataset_name": "Imported Model",
            "feature_schema": feature_schema,
            "encoded_columns": [],
            "archived": False,
            "is_imported": True,
            "original_path": str(original_path),
            "framework": framework,
        }
        with self._meta_path(model_id).open("w", encoding="utf-8") as fh:
            json.dump(meta_data, fh, indent=2)
        
        return SavedModelMeta(
            model_id=model_id,
            name=name,
            created_at=created_at,
            algorithm=algorithm,
            problem_type=problem_type,
            dataset_id=None,
            dataset_name="Imported Model",
            feature_schema=[
                FeatureSpec(
                    name=spec["name"],
                    kind=spec["kind"],
                    dtype=spec["dtype"],
                    options=spec.get("options"),
                )
                for spec in feature_schema
            ],
            encoded_columns=[],
            path=model_dir,
            archived=False,
            is_imported=True,
            original_path=str(original_path),
            framework=framework,
        )
