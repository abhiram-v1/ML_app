"""
Model Importer - Import external ML models from various formats.

Supports:
- Scikit-learn models (.pkl, .joblib)
- Keras/TensorFlow models (.h5, .keras)
- ONNX models (.onnx)
- PyTorch models (.pt, .pth)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ModelMetadata:
    """Extracted metadata from an imported model."""
    model_type: str  # e.g., "RandomForestClassifier"
    framework: str  # "sklearn", "keras", "onnx", "pytorch"
    problem_type: str  # "classification", "regression", "unknown"
    n_features: Optional[int] = None
    feature_names: List[str] = field(default_factory=list)
    feature_importances: Dict[str, float] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    classes: Optional[List[Any]] = None
    n_classes: Optional[int] = None
    input_shape: Optional[tuple] = None
    output_shape: Optional[tuple] = None
    extra_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ImportedModelInfo:
    """Information about an imported model."""
    estimator: Any  # The actual model object
    metadata: ModelMetadata
    original_path: Path
    file_format: str  # "pkl", "joblib", "h5", "keras", "onnx", "pt", "pth"


class UnsupportedFormatError(Exception):
    """Raised when an unsupported model format is encountered."""
    pass


class ModelImporter:
    """
    Utility class to import ML models from various formats.
    
    Supports detection and metadata extraction for:
    - Scikit-learn models (.pkl, .joblib)
    - Keras/TensorFlow models (.h5, .keras)
    - ONNX models (.onnx)
    - PyTorch models (.pt, .pth)
    """
    
    SUPPORTED_FORMATS = {
        '.pkl': 'sklearn',
        '.joblib': 'sklearn',
        '.h5': 'keras',
        '.keras': 'keras',
        '.onnx': 'onnx',
        '.pt': 'pytorch',
        '.pth': 'pytorch',
    }
    
    @classmethod
    def get_supported_extensions(cls) -> List[str]:
        """Return list of supported file extensions."""
        return list(cls.SUPPORTED_FORMATS.keys())
    
    @classmethod
    def is_supported(cls, path: Path) -> bool:
        """Check if a file format is supported."""
        return path.suffix.lower() in cls.SUPPORTED_FORMATS
    
    def import_model(self, path: Path) -> ImportedModelInfo:
        """
        Import a model from file.
        
        Args:
            path: Path to the model file
            
        Returns:
            ImportedModelInfo with the model and extracted metadata
            
        Raises:
            UnsupportedFormatError: If the file format is not supported
            FileNotFoundError: If the file doesn't exist
            Exception: If loading fails for other reasons
        """
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        suffix = path.suffix.lower()
        if suffix not in self.SUPPORTED_FORMATS:
            supported = ", ".join(self.SUPPORTED_FORMATS.keys())
            raise UnsupportedFormatError(
                f"Unsupported model format: {suffix}\n\n"
                f"Supported formats: {supported}"
            )
        
        framework = self.SUPPORTED_FORMATS[suffix]
        
        if framework == 'sklearn':
            return self._import_sklearn(path, suffix)
        elif framework == 'keras':
            return self._import_keras(path, suffix)
        elif framework == 'onnx':
            return self._import_onnx(path)
        elif framework == 'pytorch':
            return self._import_pytorch(path, suffix)
        else:
            raise UnsupportedFormatError(f"Unknown framework: {framework}")
    
    def _import_sklearn(self, path: Path, suffix: str) -> ImportedModelInfo:
        """Import scikit-learn model from pkl or joblib file."""
        import joblib
        import pickle
        
        # Try joblib first, then pickle
        try:
            if suffix == '.joblib':
                model = joblib.load(path)
            else:
                # Try joblib first for .pkl files (common pattern)
                try:
                    model = joblib.load(path)
                except Exception:
                    with open(path, 'rb') as f:
                        model = pickle.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load sklearn model: {e}")
        
        # Handle bundle format (from our app's ModelStore)
        estimator = model
        if isinstance(model, dict) and 'estimator' in model:
            estimator = model['estimator']
        
        metadata = self._analyze_sklearn_model(estimator)
        
        return ImportedModelInfo(
            estimator=model,  # Keep original (might be bundle)
            metadata=metadata,
            original_path=path,
            file_format=suffix.lstrip('.'),
        )
    
    def _analyze_sklearn_model(self, model: Any) -> ModelMetadata:
        """Extract metadata from a scikit-learn model."""
        model_type = type(model).__name__
        
        # Detect problem type
        problem_type = self._detect_sklearn_problem_type(model)
        
        # Get number of features
        n_features = None
        if hasattr(model, 'n_features_in_'):
            n_features = model.n_features_in_
        
        # Get feature names
        feature_names = []
        if hasattr(model, 'feature_names_in_'):
            feature_names = list(model.feature_names_in_)
        
        # Get feature importances
        feature_importances = {}
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            if feature_names:
                feature_importances = dict(zip(feature_names, importances))
            else:
                feature_importances = {f"feature_{i}": imp for i, imp in enumerate(importances)}
        elif hasattr(model, 'coef_'):
            coef = model.coef_
            if coef.ndim > 1:
                coef = np.abs(coef).mean(axis=0)  # Average across classes
            else:
                coef = np.abs(coef)
            if feature_names:
                feature_importances = dict(zip(feature_names, coef))
            else:
                feature_importances = {f"feature_{i}": float(c) for i, c in enumerate(coef)}
        
        # Get classes for classifiers
        classes = None
        n_classes = None
        if hasattr(model, 'classes_'):
            classes = list(model.classes_)
            n_classes = len(classes)
        
        # Get hyperparameters
        hyperparameters = {}
        if hasattr(model, 'get_params'):
            try:
                params = model.get_params(deep=False)
                # Filter out None and complex objects
                hyperparameters = {
                    k: v for k, v in params.items()
                    if v is not None and isinstance(v, (int, float, str, bool, list, tuple))
                }
            except Exception:
                pass
        
        return ModelMetadata(
            model_type=model_type,
            framework='sklearn',
            problem_type=problem_type,
            n_features=n_features,
            feature_names=feature_names,
            feature_importances=feature_importances,
            hyperparameters=hyperparameters,
            classes=classes,
            n_classes=n_classes,
        )
    
    def _detect_sklearn_problem_type(self, model: Any) -> str:
        """Detect whether a sklearn model is for classification or regression."""
        model_type = type(model).__name__.lower()
        
        # Check by class name patterns
        classifier_patterns = ['classifier', 'svc', 'svm', 'logistic', 'naive', 'knn']
        regressor_patterns = ['regressor', 'regression', 'svr', 'lasso', 'ridge', 'elastic']
        
        for pattern in classifier_patterns:
            if pattern in model_type:
                return 'classification'
        
        for pattern in regressor_patterns:
            if pattern in model_type:
                return 'regression'
        
        # Check by method presence
        if hasattr(model, 'predict_proba'):
            return 'classification'
        
        if hasattr(model, 'classes_'):
            return 'classification'
        
        # Default based on scikit-learn conventions
        if hasattr(model, '_estimator_type'):
            if model._estimator_type == 'classifier':
                return 'classification'
            elif model._estimator_type == 'regressor':
                return 'regression'
        
        return 'unknown'
    
    def _import_keras(self, path: Path, suffix: str) -> ImportedModelInfo:
        """Import Keras/TensorFlow model from h5 or keras file."""
        try:
            # Suppress TensorFlow warnings
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')
                
                try:
                    from tensorflow import keras
                    model = keras.models.load_model(path)
                except ImportError:
                    try:
                        import keras
                        model = keras.models.load_model(path)
                    except ImportError:
                        raise ImportError(
                            "Keras/TensorFlow not installed. "
                            "Install with: pip install tensorflow"
                        )
        except Exception as e:
            raise ValueError(f"Failed to load Keras model: {e}")
        
        metadata = self._analyze_keras_model(model)
        
        return ImportedModelInfo(
            estimator=model,
            metadata=metadata,
            original_path=path,
            file_format=suffix.lstrip('.'),
        )
    
    def _analyze_keras_model(self, model: Any) -> ModelMetadata:
        """Extract metadata from a Keras model."""
        model_type = type(model).__name__
        
        # Get input/output shapes
        input_shape = None
        output_shape = None
        try:
            if hasattr(model, 'input_shape'):
                input_shape = model.input_shape
            if hasattr(model, 'output_shape'):
                output_shape = model.output_shape
        except Exception:
            pass
        
        # Detect problem type from output layer
        problem_type = 'unknown'
        n_classes = None
        if output_shape:
            output_units = output_shape[-1] if isinstance(output_shape, tuple) else None
            if output_units == 1:
                problem_type = 'regression'
            elif output_units and output_units > 1:
                problem_type = 'classification'
                n_classes = output_units
        
        # Try to get problem type from loss function
        if hasattr(model, 'loss'):
            loss = str(model.loss).lower() if model.loss else ''
            if 'categorical' in loss or 'sparse' in loss or 'binary' in loss:
                problem_type = 'classification'
            elif 'mse' in loss or 'mae' in loss or 'mean' in loss:
                problem_type = 'regression'
        
        # Get number of features from input shape
        n_features = None
        if input_shape and len(input_shape) >= 2:
            n_features = input_shape[-1]
        
        # Get layer info
        extra_info = {}
        if hasattr(model, 'layers'):
            extra_info['n_layers'] = len(model.layers)
            extra_info['layer_types'] = [type(l).__name__ for l in model.layers]
        
        if hasattr(model, 'count_params'):
            try:
                extra_info['total_params'] = model.count_params()
            except Exception:
                pass
        
        return ModelMetadata(
            model_type=model_type,
            framework='keras',
            problem_type=problem_type,
            n_features=n_features,
            input_shape=input_shape,
            output_shape=output_shape,
            n_classes=n_classes,
            extra_info=extra_info,
        )
    
    def _import_onnx(self, path: Path) -> ImportedModelInfo:
        """Import ONNX model."""
        try:
            import onnx
            model = onnx.load(str(path))
            onnx.checker.check_model(model)
        except ImportError:
            raise ImportError(
                "ONNX not installed. "
                "Install with: pip install onnx"
            )
        except Exception as e:
            raise ValueError(f"Failed to load ONNX model: {e}")
        
        metadata = self._analyze_onnx_model(model)
        
        return ImportedModelInfo(
            estimator=model,
            metadata=metadata,
            original_path=path,
            file_format='onnx',
        )
    
    def _analyze_onnx_model(self, model: Any) -> ModelMetadata:
        """Extract metadata from an ONNX model."""
        model_type = "ONNX Model"
        
        # Get input/output info
        input_shape = None
        output_shape = None
        n_features = None
        feature_names = []
        
        try:
            if model.graph.input:
                input_info = model.graph.input[0]
                feature_names.append(input_info.name)
                if input_info.type.tensor_type.shape.dim:
                    dims = [d.dim_value for d in input_info.type.tensor_type.shape.dim]
                    input_shape = tuple(dims)
                    if len(dims) >= 2:
                        n_features = dims[-1]
            
            if model.graph.output:
                output_info = model.graph.output[0]
                if output_info.type.tensor_type.shape.dim:
                    dims = [d.dim_value for d in output_info.type.tensor_type.shape.dim]
                    output_shape = tuple(dims)
        except Exception:
            pass
        
        # Try to detect problem type
        problem_type = 'unknown'
        n_classes = None
        if output_shape and len(output_shape) >= 1:
            output_size = output_shape[-1]
            if output_size == 1:
                problem_type = 'regression'
            elif output_size > 1:
                problem_type = 'classification'
                n_classes = output_size
        
        # Get model metadata
        extra_info = {}
        if hasattr(model, 'producer_name') and model.producer_name:
            extra_info['producer'] = model.producer_name
        if hasattr(model, 'model_version'):
            extra_info['version'] = model.model_version
        if hasattr(model, 'doc_string') and model.doc_string:
            extra_info['description'] = model.doc_string
        
        return ModelMetadata(
            model_type=model_type,
            framework='onnx',
            problem_type=problem_type,
            n_features=n_features,
            feature_names=feature_names,
            input_shape=input_shape,
            output_shape=output_shape,
            n_classes=n_classes,
            extra_info=extra_info,
        )
    
    def _import_pytorch(self, path: Path, suffix: str) -> ImportedModelInfo:
        """Import PyTorch model from pt or pth file."""
        try:
            import torch
            # Load with weights_only=False to support custom classes
            # Note: This can be a security risk for untrusted files
            model = torch.load(path, map_location='cpu', weights_only=False)
        except ImportError:
            raise ImportError(
                "PyTorch not installed. "
                "Install with: pip install torch"
            )
        except Exception as e:
            raise ValueError(f"Failed to load PyTorch model: {e}")
        
        metadata = self._analyze_pytorch_model(model)
        
        return ImportedModelInfo(
            estimator=model,
            metadata=metadata,
            original_path=path,
            file_format=suffix.lstrip('.'),
        )
    
    def _analyze_pytorch_model(self, model: Any) -> ModelMetadata:
        """Extract metadata from a PyTorch model."""
        import torch
        
        model_type = type(model).__name__
        
        # Check if it's a state dict or full model
        is_state_dict = isinstance(model, dict) and all(
            isinstance(k, str) for k in model.keys()
        )
        
        extra_info = {}
        n_features = None
        
        if is_state_dict:
            model_type = "PyTorch State Dict"
            # Try to infer structure from state dict keys
            extra_info['layer_names'] = list(model.keys())[:10]
            extra_info['n_parameters'] = sum(
                v.numel() for v in model.values() if isinstance(v, torch.Tensor)
            )
            
            # Try to get input features from first layer
            for key, value in model.items():
                if isinstance(value, torch.Tensor) and value.dim() >= 2:
                    if 'weight' in key.lower():
                        n_features = value.shape[1]
                        break
        else:
            # Full model
            if hasattr(model, 'modules'):
                modules = list(model.modules())
                extra_info['n_layers'] = len(modules)
                extra_info['layer_types'] = [type(m).__name__ for m in modules[:10]]
            
            if hasattr(model, 'parameters'):
                try:
                    params = list(model.parameters())
                    extra_info['n_parameters'] = sum(p.numel() for p in params)
                    
                    # Try to get input features from first layer
                    if params and params[0].dim() >= 2:
                        n_features = params[0].shape[1]
                except Exception:
                    pass
        
        # PyTorch models are harder to detect problem type
        # Default to unknown
        problem_type = 'unknown'
        
        return ModelMetadata(
            model_type=model_type,
            framework='pytorch',
            problem_type=problem_type,
            n_features=n_features,
            extra_info=extra_info,
        )
