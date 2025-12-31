from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib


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


class ModelStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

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
        model_id = uuid.uuid4().hex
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
