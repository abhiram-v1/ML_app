"""
Code generator to export pipeline structure to Python code.
"""
from __future__ import annotations

import json
from typing import Dict, List, Set, Any, Optional
from pathlib import Path

from .pipeline import GraphModel
from .nodes import NodeInstance, Connection


class PipelineCodeGenerator:
    """Generates Python code from a pipeline graph."""
    
    def __init__(self, graph: GraphModel, dataset_manager: Any = None) -> None:
        self.graph = graph
        self.dataset_manager = dataset_manager
        self._node_variables: Dict[str, str] = {}  # node_id -> variable_name
        self._imports: Set[str] = set()
        self._variable_counter = 0
    
    def generate(self) -> str:
        """Generate Python code from the pipeline graph."""
        if not self.graph.nodes:
            return self._generate_empty_template()
        
        # Get topological order
        ordered_nodes = self._topological_sort()
        
        # Generate code sections
        imports = self._generate_imports(ordered_nodes)
        dataset_loading = self._generate_dataset_loading()
        pipeline_code = self._generate_pipeline_code(ordered_nodes)
        main_section = self._generate_main_section()
        
        # Combine all sections
        code = f'''"""
Generated Pipeline Code
This code was automatically generated from the Aurora ML Builder pipeline.
You can modify and use this code independently.
"""

{imports}

{dataset_loading}

{pipeline_code}

{main_section}
'''
        return code
    
    def _topological_sort(self) -> List[str]:
        """Get nodes in topological order."""
        incoming_count: Dict[str, int] = {node_id: 0 for node_id in self.graph.nodes}
        for connection in self.graph.connections:
            incoming_count[connection.target_node] = incoming_count.get(connection.target_node, 0) + 1

        ready = [node_id for node_id, count in incoming_count.items() if count == 0]
        ordered: List[str] = []

        while ready:
            node_id = ready.pop()
            ordered.append(node_id)
            for connection in list(self.graph.connections):
                if connection.source_node == node_id:
                    incoming_count[connection.target_node] -= 1
                    if incoming_count[connection.target_node] == 0:
                        ready.append(connection.target_node)

        if len(ordered) != len(self.graph.nodes):
            # If cycle detected, return nodes in arbitrary order
            return list(self.graph.nodes.keys())
        return ordered
    
    def _generate_imports(self, ordered_nodes: List[str]) -> str:
        """Generate import statements based on node types used."""
        imports = set()
        
        # Always include these
        imports.add("import pandas as pd")
        imports.add("import numpy as np")
        
        # Check which node types are used
        node_types = {self.graph.nodes[node_id].definition.type_name for node_id in ordered_nodes}
        
        # Add sklearn imports based on node types
        if any(nt in ["random_forest", "gradient_boosting", "adaboost"] for nt in node_types):
            imports.add("from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor")
            imports.add("from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor")
            imports.add("from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor")
        
        if "svm" in node_types:
            imports.add("from sklearn.svm import SVC, SVR")
        
        if "logistic_regression" in node_types:
            imports.add("from sklearn.linear_model import LogisticRegression")
        
        if "linear_regression" in node_types:
            imports.add("from sklearn.linear_model import LinearRegression, SGDRegressor, Ridge, Lasso, ElasticNet")
            # Check if any linear regression node has degree > 1, indicating polynomial features needed
            needs_poly = False
            for node_id, node_instance in self.graph.nodes.items():
                if node_instance.definition.type_name == "linear_regression":
                    degree = int(node_instance.properties.get("degree", "1") or "1")
                    if degree > 1:
                        needs_poly = True
                        break
            if needs_poly:
                imports.add("from sklearn.preprocessing import PolynomialFeatures")
        
        if "knn" in node_types:
            imports.add("from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor")
        
        if "naive_bayes" in node_types:
            imports.add("from sklearn.naive_bayes import GaussianNB")
        
        if "kmeans" in node_types:
            imports.add("from sklearn.cluster import KMeans")
        
        if "train_test_split" in node_types:
            imports.add("from sklearn.model_selection import train_test_split")
        if "hyperparameter_tuner" in node_types:
            imports.add("from sklearn.model_selection import GridSearchCV")
            imports.add("from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor")
        
        if "data_balancer" in node_types:
            imports.add("from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN, BorderlineSMOTE")
            imports.add("from imblearn.under_sampling import RandomUnderSampler, EditedNearestNeighbours, TomekLinks")
            imports.add("from imblearn.combine import SMOTETomek, SMOTEENN")
        
        if "metrics" in node_types:
            imports.add("from sklearn.metrics import accuracy_score, classification_report, confusion_matrix")
            imports.add("from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score")
            imports.add("from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score")
        
        if any(nt in ["histogram", "scatter_plot", "feature_distribution", "correlation_heatmap", "box_plot", "line_plot"] for nt in node_types):
            imports.add("import matplotlib.pyplot as plt")
            imports.add("import seaborn as sns")
        
        # Sort imports
        sorted_imports = sorted(imports)
        return "\n".join(sorted_imports)
    
    def _generate_dataset_loading(self) -> str:
        """Generate dataset loading code."""
        dataset_nodes = [
            node_id for node_id, node in self.graph.nodes.items()
            if node.definition.type_name == "dataset"
        ]
        
        if not dataset_nodes:
            return "# No dataset nodes found in pipeline"
        
        code_lines = ["# Load datasets"]
        for node_id in dataset_nodes:
            node = self.graph.nodes[node_id]
            dataset_id = node.properties.get("dataset_id", "")
            
            if self.dataset_manager and dataset_id:
                try:
                    dataset_ref = self.dataset_manager.get_dataset(dataset_id)
                    if dataset_ref:
                        file_path = dataset_ref.source_path
                        var_name = self._get_variable_name(node_id)
                        
                        # Determine file type and load accordingly
                        suffix = file_path.suffix.lower()
                        if suffix == ".csv":
                            code_lines.append(f'{var_name}_df = pd.read_csv(r"{file_path}")')
                        elif suffix == ".json":
                            code_lines.append(f'{var_name}_df = pd.read_json(r"{file_path}")')
                        elif suffix in [".xls", ".xlsx"]:
                            code_lines.append(f'{var_name}_df = pd.read_excel(r"{file_path}")')
                        else:
                            code_lines.append(f'# TODO: Load dataset from {file_path}')
                            code_lines.append(f'{var_name}_df = None  # Please load your dataset here')
                        
                        # Set target column if specified
                        target_col = node.properties.get("target_column") or dataset_ref.target_column
                        if target_col:
                            code_lines.append(f'{var_name}_target = "{target_col}"')
                        else:
                            code_lines.append(f'{var_name}_target = None  # Please specify target column')
                        
                        code_lines.append("")
                except Exception:
                    code_lines.append(f"# TODO: Load dataset for node {node_id}")
                    code_lines.append(f"{self._get_variable_name(node_id)}_df = None")
                    code_lines.append("")
        
        return "\n".join(code_lines) if code_lines else "# No datasets to load"
    
    def _generate_pipeline_code(self, ordered_nodes: List[str]) -> str:
        """Generate the main pipeline code."""
        code_lines = ["# Pipeline execution"]
        code_lines.append("")
        
        # Track variable assignments
        port_values: Dict[tuple, str] = {}  # (node_id, port_name) -> variable_name
        
        for node_id in ordered_nodes:
            node = self.graph.nodes[node_id]
            var_name = self._get_variable_name(node_id)
            node_type = node.definition.type_name
            
            # Collect inputs
            inputs = self._collect_inputs(node_id, port_values)
            
            # Generate code for this node
            node_code = self._generate_node_code(node, var_name, inputs, node_type)
            if node_code:
                code_lines.append(node_code)
                code_lines.append("")
                
                # Track outputs - handle different output structures
                outputs = self._get_node_outputs(node, node_type)
                for output_port in outputs:
                    # For nodes that output structured data, create appropriate variable references
                    if output_port == "dataframe":
                        port_values[(node_id, output_port)] = f"{var_name}_data"
                    elif output_port == "train":
                        port_values[(node_id, output_port)] = f"{var_name}_train"
                    elif output_port == "test":
                        port_values[(node_id, output_port)] = f"{var_name}_test"
                    elif output_port == "model":
                        port_values[(node_id, output_port)] = f"{var_name}_model"
                    elif output_port in ("parameters", "best_params"):
                        port_values[(node_id, output_port)] = f"{var_name}_params"
                    elif output_port == "test_data":
                        port_values[(node_id, output_port)] = f"{var_name}_test"
                    else:
                        port_values[(node_id, output_port)] = var_name
        
        return "\n".join(code_lines)
    
    def _collect_inputs(self, node_id: str, port_values: Dict[tuple, str]) -> Dict[str, str]:
        """Collect input variable names for a node."""
        inputs: Dict[str, str] = {}
        for connection in self.graph.connections:
            if connection.target_node != node_id:
                continue
            key = (connection.source_node, connection.source_port)
            if key in port_values:
                inputs[connection.target_port] = port_values[key]
        return inputs
    
    def _get_node_outputs(self, node: NodeInstance, node_type: str) -> List[str]:
        """Get output port names for a node."""
        if node.definition.supports_dynamic_outputs:
            effective_outputs = node.get_effective_outputs()
            return [spec.name for spec in effective_outputs]
        return [spec.name for spec in node.definition.outputs]
    
    def _generate_node_code(self, node: NodeInstance, var_name: str, inputs: Dict[str, str], node_type: str) -> Optional[str]:
        """Generate code for a specific node."""
        props = node.properties
        
        if node_type == "dataset":
            dataset_var = f"{var_name}_df"
            target_var = f"{var_name}_target"
            return f'''# Dataset: {node.definition.display_name}
{var_name}_data = {dataset_var}.copy()
{var_name}_target_col = {target_var}'''
        
        elif node_type == "train_test_split":
            data_var = inputs.get("dataframe", "data")
            test_size = props.get("test_size", "0.2")
            random_state = props.get("random_state", "42")
            return f'''# Train-Test Split
{var_name}_X_train, {var_name}_X_test, {var_name}_y_train, {var_name}_y_test = train_test_split(
    {data_var}.drop(columns=[{data_var}_target_col], errors="ignore"),
    {data_var}[{data_var}_target_col],
    test_size={test_size},
    random_state={random_state}
)
# Package as dictionaries for pipeline compatibility
{var_name}_train = {{"X": {var_name}_X_train, "y": {var_name}_y_train}}
{var_name}_test = {{"X": {var_name}_X_test, "y": {var_name}_y_test}}'''
        
        elif node_type == "data_balancer":
            method = props.get("method", "none").lower()
            train_var = inputs.get("train", "train_data")
            test_var = inputs.get("test", "test_data")
            random_state = props.get("random_state", "42")
            
            if method in ("none", "", "off", "select"):
                return f'''# Data Balancer: {method} (no balancing applied)
{var_name}_X_train = {train_var}["X"]
{var_name}_y_train = {train_var}["y"]
{var_name}_X_test = {test_var}["X"]
{var_name}_y_test = {test_var}["y"]'''
            else:
                # Map method names to class names
                method_map = {
                    "smote": "SMOTE",
                    "random_oversampling": "RandomOverSampler",
                    "random_undersampling": "RandomUnderSampler",
                    "adasyn": "ADASYN",
                    "borderline_smote": "BorderlineSMOTE",
                    "tomek_links": "TomekLinks",
                    "edited_nearest_neighbours": "EditedNearestNeighbours",
                    "smote_tomek": "SMOTETomek",
                    "smote_enn": "SMOTEENN",
                }
                
                class_name = method_map.get(method, "SMOTE")
                # TomekLinks and EditedNearestNeighbours don't use random_state
                if method in ("tomek_links", "edited_nearest_neighbours"):
                    resampler_init = f"{class_name}()"
                else:
                    resampler_init = f"{class_name}(random_state={random_state})"
                
                resampler_var = f"{var_name}_resampler"
                return f'''# Data Balancer ({method.replace('_', ' ').title()})
{resampler_var} = {resampler_init}
{var_name}_X_train, {var_name}_y_train = {resampler_var}.fit_resample({train_var}["X"], {train_var}["y"])
{var_name}_X_test = {test_var}["X"]
{var_name}_y_test = {test_var}["y"]'''
        
        elif node_type == "hyperparameter_tuner":
            train_var = inputs.get("train", "train_data")
            test_var = inputs.get("test", "test_data")
            base_model = props.get("base_model", "random_forest")
            target_col = props.get("target_column", "target")
            return f'''# Hyperparameter Tuner (base_model={base_model}, target={target_col})
{var_name}_base = RandomForestClassifier(n_estimators=100, random_state=42)  # placeholder: use {base_model}
{var_name}_param_grid = {{"n_estimators": [100, 200], "max_depth": [3, 5, None]}}
{var_name}_search = GridSearchCV({var_name}_base, {var_name}_param_grid, cv=3, scoring="accuracy", n_jobs=-1)
{var_name}_search.fit({train_var}["X"], {train_var}["y"])
{var_name}_model = {var_name}_search.best_estimator_
{var_name}_params = {var_name}_search.best_params_'''
        
        elif node_type == "random_forest":
            train_var = inputs.get("train", "train_data")
            params_var = inputs.get("parameters")
            n_estimators = props.get("n_estimators", "200")
            max_depth = props.get("max_depth", "None")
            random_state = props.get("random_state", "42")
            problem_type = props.get("problem_type", "classification")
            model_class = "RandomForestClassifier" if problem_type == "classification" else "RandomForestRegressor"
            max_depth_str = max_depth if max_depth != "None" else "None"
            if params_var:
                return f'''# Random Forest (tuned parameters from {params_var})
{var_name}_model = {model_class}(**{params_var})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
            return f'''# Random Forest
{var_name}_model = {model_class}(
    n_estimators={n_estimators},
    max_depth={max_depth_str},
    random_state={random_state}
)
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
        
        elif node_type == "svm":
            train_var = inputs.get("train", "train_data")
            params_var = inputs.get("parameters")
            kernel = props.get("kernel", '"rbf"')
            c = props.get("c", "1.0")
            gamma = props.get("gamma", '"scale"')
            problem_type = props.get("problem_type", "classification")
            model_class = "SVC" if problem_type == "classification" else "SVR"
            if params_var:
                return f'''# SVM (tuned parameters from {params_var})
{var_name}_model = {model_class}(**{params_var})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
            return f'''# SVM
{var_name}_model = {model_class}(kernel={kernel}, C={c}, gamma={gamma})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
        
        elif node_type == "logistic_regression":
            train_var = inputs.get("train", "train_data")
            params_var = inputs.get("parameters")
            c = props.get("c", "1.0")
            max_iter = props.get("max_iter", "1000")
            random_state = props.get("random_state", "42")
            if params_var:
                return f'''# Logistic Regression (tuned parameters from {params_var})
{var_name}_model = LogisticRegression(**{params_var})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
            return f'''# Logistic Regression
{var_name}_model = LogisticRegression(C={c}, max_iter={max_iter}, random_state={random_state})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
        
        elif node_type == "linear_regression":
            train_var = inputs.get("train", "train_data")
            test_var = inputs.get("test", "test_data")
            
            # Get parameters
            degree = int(props.get("degree", "1") or "1")
            solver = props.get("solver", "normal").lower()
            loss = props.get("loss", "squared_error").lower()
            regularization = props.get("regularization", "none").lower()
            alpha = float(props.get("alpha", "1.0") or "1.0")
            l1_ratio = float(props.get("l1_ratio", "0.5") or "0.5")
            fit_intercept = props.get("fit_intercept", "true").lower() == "true"
            max_iter = int(props.get("max_iter", "1000") or "1000")
            learning_rate = props.get("learning_rate", "constant").lower()
            learning_rate_init = float(props.get("learning_rate_init", "0.01") or "0.01")
            random_state = int(props.get("random_state", "42") or "42")
            tol = float(props.get("tolerance", "0.001") or "0.001")
            include_bias = props.get("include_bias", "true").lower() == "true"
            interaction_only = props.get("interaction_only", "false").lower() == "true"
            
            code_lines = []
            
            # Apply polynomial features if degree > 1
            if degree > 1:
                code_lines.append(f'''# Polynomial Features
{var_name}_poly = PolynomialFeatures(degree={degree}, include_bias={include_bias}, interaction_only={interaction_only})
{var_name}_X_train_poly = {var_name}_poly.fit_transform({train_var}["X"])
{var_name}_X_test_poly = {var_name}_poly.transform({test_var}["X"])''')
                X_train_var = f"{var_name}_X_train_poly"
                X_test_var = f"{var_name}_X_test_poly"
            else:
                X_train_var = f'{train_var}["X"]'
                X_test_var = f'{test_var}["X"]'
            
            # Build model
            if solver == "sgd":
                penalty_map = {"none": None, "l1": "l1", "l2": "l2", "elasticnet": "elasticnet"}
                penalty = penalty_map.get(regularization, None)
                penalty_str = f', penalty="{penalty}"' if penalty else ', penalty=None'
                alpha_str = f', alpha={alpha}' if penalty else ''
                l1_ratio_str = f', l1_ratio={l1_ratio}' if penalty == "elasticnet" else ''
                code_lines.append(f'''# SGD Regression
{var_name}_model = SGDRegressor(
    loss="{loss}",
    fit_intercept={fit_intercept},
    max_iter={max_iter},
    learning_rate="{learning_rate}",
    eta0={learning_rate_init},
    random_state={random_state},
    tol={tol}{penalty_str}{alpha_str}{l1_ratio_str}
)''')
            else:
                if regularization == "ridge" or regularization == "l2":
                    code_lines.append(f'''# Ridge Regression
{var_name}_model = Ridge(alpha={alpha}, fit_intercept={fit_intercept}, max_iter={max_iter}, tol={tol}, random_state={random_state})''')
                elif regularization == "lasso" or regularization == "l1":
                    code_lines.append(f'''# Lasso Regression
{var_name}_model = Lasso(alpha={alpha}, fit_intercept={fit_intercept}, max_iter={max_iter}, tol={tol}, random_state={random_state})''')
                elif regularization == "elasticnet":
                    code_lines.append(f'''# ElasticNet Regression
{var_name}_model = ElasticNet(alpha={alpha}, l1_ratio={l1_ratio}, fit_intercept={fit_intercept}, max_iter={max_iter}, tol={tol}, random_state={random_state})''')
                else:
                    code_lines.append(f'''# Linear Regression (Normal Equation)
{var_name}_model = LinearRegression(fit_intercept={fit_intercept})''')
            
            code_lines.append(f'''{var_name}_model.fit({X_train_var}, {train_var}["y"])''')
            
            return "\n".join(code_lines)
        
        elif node_type == "knn":
            train_var = inputs.get("train", "train_data")
            params_var = inputs.get("parameters")
            n_neighbors = props.get("n_neighbors", "5")
            problem_type = props.get("problem_type", "classification")
            model_class = "KNeighborsClassifier" if problem_type == "classification" else "KNeighborsRegressor"
            if params_var:
                return f'''# K-Nearest Neighbors (tuned parameters from {params_var})
{var_name}_model = {model_class}(**{params_var})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
            return f'''# K-Nearest Neighbors
{var_name}_model = {model_class}(n_neighbors={n_neighbors})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
        
        elif node_type == "naive_bayes":
            train_var = inputs.get("train", "train_data")
            params_var = inputs.get("parameters")
            if params_var:
                return f'''# Naive Bayes (tuned parameters from {params_var})
{var_name}_model = GaussianNB(**{params_var})
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
            return f'''# Naive Bayes
{var_name}_model = GaussianNB()
{var_name}_model.fit({train_var}["X"], {train_var}["y"])'''
        
        elif node_type == "metrics":
            test_var = inputs.get("test_data", "test_data")
            model_var = inputs.get("models", "model")
            return f'''# Metrics Evaluation
{var_name}_test_X = {test_var}["X"]
{var_name}_test_y = {test_var}["y"]
{var_name}_predictions = {model_var}.predict({var_name}_test_X)
{var_name}_accuracy = accuracy_score({var_name}_test_y, {var_name}_predictions)
print(f"Accuracy: {{ {var_name}_accuracy }}")
print(classification_report({var_name}_test_y, {var_name}_predictions))'''
        
        else:
            # Generic node - generate placeholder
            return f'''# {node.definition.display_name} (node type: {node_type})
# TODO: Implement {node_type} node
{var_name} = None  # Please implement this node manually'''
    
    def _get_variable_name(self, node_id: str) -> str:
        """Get a Python variable name for a node."""
        if node_id in self._node_variables:
            return self._node_variables[node_id]
        
        node = self.graph.nodes[node_id]
        # Create a clean variable name from node type and ID
        node_type = node.definition.type_name
        base_name = node_type.replace("_", "")
        var_name = f"{base_name}_{self._variable_counter}"
        self._variable_counter += 1
        self._node_variables[node_id] = var_name
        return var_name
    
    def _generate_main_section(self) -> str:
        """Generate main execution section."""
        return '''# Main execution
if __name__ == "__main__":
    print("Pipeline execution completed!")
    # Add your custom code here
'''
    
    def _generate_empty_template(self) -> str:
        """Generate empty template when no nodes exist."""
        return '''"""
Generated Pipeline Code
This code was automatically generated from the Aurora ML Builder pipeline.
"""

import pandas as pd
import numpy as np

# No nodes in pipeline. Please add nodes to generate code.

if __name__ == "__main__":
    print("Empty pipeline - no code to execute")
'''

