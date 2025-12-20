"""
Python bindings wrapper for C++ visualization engine.
"""
from __future__ import annotations

import sys
from typing import Optional, Any, Dict
import numpy as np
import pandas as pd

# Try to import C++ module
# Import from the same directory where the .pyd file is located
try:
    import importlib.util
    import os
    from pathlib import Path
    
    # On Windows, add Qt bin directory to PATH for DLL loading
    if sys.platform == "win32":
        # Common Qt installation paths
        qt_paths = [
            r"C:\Qt\6.10.1\msvc2022_64\bin",
            r"C:\Qt\6.9.0\msvc2022_64\bin",
            r"C:\Qt\6.8.0\msvc2022_64\bin",
        ]
        for qt_path in qt_paths:
            if os.path.exists(qt_path) and qt_path not in os.environ.get("PATH", ""):
                os.environ["PATH"] = qt_path + os.pathsep + os.environ.get("PATH", "")
                break
    
    # Get the directory where this file is located
    current_dir = Path(__file__).parent
    pyd_path = current_dir / "cpp_viz.pyd"
    
    if pyd_path.exists():
        # Load the module from the specific path
        spec = importlib.util.spec_from_file_location("cpp_viz", str(pyd_path))
        cpp_viz = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cpp_viz)
        CPP_VIZ_AVAILABLE = True
    else:
        # Fallback to regular import
        import cpp_viz
        CPP_VIZ_AVAILABLE = True
except (ImportError, FileNotFoundError, AttributeError, OSError) as e:
    # Debug: uncomment to see the actual error
    # import traceback
    # traceback.print_exc()
    CPP_VIZ_AVAILABLE = False
    cpp_viz = None


class CppVizEngine:
    """Python wrapper for C++ visualization engine."""
    
    def __init__(self) -> None:
        if not CPP_VIZ_AVAILABLE:
            raise ImportError(
                "C++ visualization module not available. "
                "Please build the C++ library first using the build scripts in cpp_viz/"
            )
        self._engine = cpp_viz.VizEngine()
    
    def create_scatter_plot(
        self,
        x: np.ndarray | pd.Series,
        y: np.ndarray | pd.Series,
        z: Optional[np.ndarray | pd.Series] = None,
        colors: Optional[np.ndarray | pd.Series] = None,
        is_3d: bool = False,
        title: str = "Scatter Plot",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create a scatter plot widget."""
        x_arr = self._to_numpy_array(x)
        y_arr = self._to_numpy_array(y)
        z_arr = self._to_numpy_array(z) if z is not None else np.array([])
        colors_arr = self._to_numpy_array(colors) if colors is not None else np.array([])
        
        # Convert properties dict to string dict for C++
        props_dict = self._convert_properties(properties)
        
        try:
            # Convert Python dict to pybind11 dict (it expects a dict, not a map)
            # pybind11 will handle the conversion automatically
            result = self._engine.create_scatter_plot(
                x_arr, y_arr, z_arr, colors_arr, is_3d, title, props_dict
            )
            return result
        except TypeError:
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_scatter_plot(x_arr, y_arr, z_arr, colors_arr, is_3d, title)
    
    def create_roc_curve(
        self,
        fpr: np.ndarray | pd.Series,
        tpr: np.ndarray | pd.Series,
        auc: float,
        title: str = "ROC Curve",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create an ROC curve widget."""
        fpr_arr = self._to_numpy_array(fpr)
        tpr_arr = self._to_numpy_array(tpr)
        
        # Convert and map properties: UI names -> C++ names
        # Convert to string dict first, then map property names
        props_dict = self._convert_properties(properties)
        
        # Map UI property names to C++ property names
        mapped_props = {}
        for key, value in props_dict.items():
            if key == "curve_color":
                mapped_props["line_color"] = value
            elif key == "diagonal_color":
                mapped_props["diagonal_line_color"] = value
            elif key == "curve_width":
                mapped_props["line_width"] = value
            else:
                mapped_props[key] = value
        
        # Try with properties first, fallback to without if old library
        try:
            # Pass as Python dict - pybind11 will convert it to py::dict
            result = self._engine.create_roc_curve(fpr_arr, tpr_arr, auc, title, mapped_props)
            return result
        except TypeError:
            # Old library doesn't have properties parameter - call without it
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_roc_curve(fpr_arr, tpr_arr, auc, title)
    
    def create_pr_curve(
        self,
        precision: np.ndarray | pd.Series,
        recall: np.ndarray | pd.Series,
        ap: float,
        title: str = "Precision-Recall Curve",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create a Precision-Recall curve widget."""
        precision_arr = self._to_numpy_array(precision)
        recall_arr = self._to_numpy_array(recall)
        
        # Convert and map properties: UI names -> C++ names
        props_dict = self._convert_properties(properties)
        mapped_props = {}
        for key, value in props_dict.items():
            if key == "curve_color":
                mapped_props["line_color"] = value
            elif key == "curve_width":
                mapped_props["line_width"] = value
            else:
                mapped_props[key] = value
        
        try:
            return self._engine.create_pr_curve(precision_arr, recall_arr, ap, title, mapped_props)
        except TypeError:
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_pr_curve(precision_arr, recall_arr, ap, title)
    
    def create_confusion_matrix(
        self,
        matrix: np.ndarray,
        labels: Optional[list[str]] = None,
        title: str = "Confusion Matrix",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create a confusion matrix widget."""
        matrix_arr = np.asarray(matrix, dtype=np.int32)
        labels_list = labels or []
        
        props_dict = self._convert_properties(properties)
        try:
            return self._engine.create_confusion_matrix(matrix_arr, labels_list, title, props_dict)
        except TypeError:
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_confusion_matrix(matrix_arr, labels_list, title)
    
    def create_feature_distribution(
        self,
        data: np.ndarray | pd.Series,
        bins: int = 30,
        title: str = "Feature Distribution",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create a feature distribution histogram widget."""
        data_arr = self._to_numpy_array(data)
        
        props_dict = self._convert_properties(properties)
        # Map UI property names
        mapped_props = {}
        for key, value in props_dict.items():
            if key == "bar_color":
                mapped_props["bar_color"] = value
            else:
                mapped_props[key] = value
        
        try:
            return self._engine.create_feature_distribution(data_arr, bins, title, mapped_props)
        except TypeError:
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_feature_distribution(data_arr, bins, title)
    
    def create_correlation_heatmap(
        self,
        correlation_matrix: np.ndarray,
        labels: Optional[list[str]] = None,
        title: str = "Correlation Heatmap",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create a correlation heatmap widget."""
        matrix_arr = np.asarray(correlation_matrix, dtype=np.float64)
        labels_list = labels or []
        
        props_dict = self._convert_properties(properties)
        try:
            return self._engine.create_correlation_heatmap(matrix_arr, labels_list, title, props_dict)
        except TypeError:
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_correlation_heatmap(matrix_arr, labels_list, title)
    
    def create_loss_curve(
        self,
        epochs: np.ndarray | pd.Series,
        train_loss: np.ndarray | pd.Series,
        val_loss: Optional[np.ndarray | pd.Series] = None,
        title: str = "Loss Curve",
        properties: Optional[Dict[str, Any]] = None
    ) -> Any:  # Returns QWidget
        """Create a loss curve widget."""
        epochs_arr = self._to_numpy_array(epochs)
        train_loss_arr = self._to_numpy_array(train_loss)
        val_loss_arr = self._to_numpy_array(val_loss) if val_loss is not None else np.array([])
        
        props_dict = self._convert_properties(properties)
        try:
            return self._engine.create_loss_curve(epochs_arr, train_loss_arr, val_loss_arr, title, props_dict)
        except TypeError:
            print("Warning: C++ library doesn't support properties parameter. Please rebuild: cd cpp_viz && build.bat")
            return self._engine.create_loss_curve(epochs_arr, train_loss_arr, val_loss_arr, title)
    
    @staticmethod
    def _to_numpy_array(data: np.ndarray | pd.Series | Any) -> np.ndarray:
        """Convert input to numpy array."""
        if isinstance(data, pd.Series):
            return data.values
        elif isinstance(data, np.ndarray):
            return data
        else:
            return np.asarray(data)
    
    @staticmethod
    def _convert_properties(properties: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """Convert properties dict to string dict for C++ (pybind11 expects string values)."""
        if not properties:
            return {}
        
        result = {}
        for key, value in properties.items():
            # Convert all values to strings (C++ expects string map)
            if value is None:
                continue
            
            # Explicit conversion for different types
            if isinstance(value, bool):
                # Convert bool to lowercase string for C++
                result[str(key)] = "true" if value else "false"
            elif isinstance(value, (int, float)):
                # Convert numbers to string
                result[str(key)] = str(value)
            else:
                # Convert everything else to string
                result[str(key)] = str(value)
        
        return result

