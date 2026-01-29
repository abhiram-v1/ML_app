"""
Synthetic Dataset Generator Node

This node allows users to generate synthetic datasets for testing models or creating
training data. It supports:
- JSON schema definition for dataset structure
- Multiple output formats (CSV, JSON, Excel)
- Various data generation strategies (random, sequential, categorical, etc.)

The dataset definition can be provided as:
1. A JSON string in the node properties
2. A JSON file path
3. Python code that generates the dataset

Example JSON Schema:
{
    "name": "Synthetic Customer Data",
    "rows": 1000,
    "columns": [
        {
            "name": "customer_id",
            "type": "sequential",
            "start": 1
        },
        {
            "name": "age",
            "type": "random",
            "distribution": "normal",
            "mean": 35,
            "std": 10,
            "min": 18,
            "max": 80
        },
        {
            "name": "income",
            "type": "random",
            "distribution": "normal",
            "mean": 50000,
            "std": 15000,
            "min": 20000,
            "max": 150000
        },
        {
            "name": "category",
            "type": "categorical",
            "values": ["A", "B", "C"],
            "weights": [0.5, 0.3, 0.2]
        },
        {
            "name": "purchased",
            "type": "categorical",
            "values": [0, 1],
            "weights": [0.7, 0.3]
        }
    ]
}
"""

from ml_builder.core.node_sdk import Node, Input, Output, Dropdown, TextArea
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class SyntheticDatasetGenerator(Node):
    """
    Synthetic Dataset Generator Node
    
    Generates synthetic datasets based on a JSON schema definition.
    Supports multiple output formats and various data generation strategies.
    """
    
    __node_name__ = "Synthetic Dataset Generator"
    __category__ = "Data Generation"
    
    # Inputs (optional - can use saved model to generate compatible data)
    model_input = Input(type="model", required=False, label="Saved Model (for compatible schema)")
    
    # Parameters
    dataset_schema = TextArea(
        default="""{
    "name": "Synthetic Dataset",
    "rows": 100,
    "columns": [
        {
            "name": "feature_1",
            "type": "random",
            "distribution": "normal",
            "mean": 0,
            "std": 1
        },
        {
            "name": "feature_2",
            "type": "random",
            "distribution": "uniform",
            "min": 0,
            "max": 100
        }
    ]
}""",
        label="Dataset Schema (JSON)",
        placeholder="Enter JSON schema for dataset structure..."
    )
    
    output_format = Dropdown(
        options=["csv", "json", "excel", "dataframe"],
        default="dataframe",
        label="Output Format"
    )
    
    output_path = Input(
        type="any",
        required=False,
        label="Output Path (optional, for file formats)"
    )
    
    random_seed = Input(
        type="any",
        required=False,
        label="Random Seed (optional)"
    )
    
    # Outputs
    dataframe = Output(type="dataframe", label="Generated DataFrame")
    dataset_id = Output(type="any", label="Dataset ID (if saved to manager)")
    file_path = Output(type="any", label="File Path (if saved to file)")
    
    def run(
        self,
        model_input=None,
        dataset_schema: str = "",
        output_format: str = "dataframe",
        output_path: Optional[str] = None,
        random_seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generate synthetic dataset based on schema.
        
        Args:
            model_input: Optional saved model to extract feature schema from
            dataset_schema: JSON string defining dataset structure
            output_format: Format to output (csv, json, excel, dataframe)
            output_path: Optional file path to save dataset
            random_seed: Optional random seed for reproducibility
            
        Returns:
            Dictionary with:
                - dataframe: Generated pandas DataFrame
                - dataset_id: Dataset ID if saved to manager
                - file_path: File path if saved to file
        """
        # Set random seed if provided
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # Parse schema
        try:
            if isinstance(dataset_schema, str):
                schema = json.loads(dataset_schema)
            elif isinstance(dataset_schema, dict):
                schema = dataset_schema
            else:
                raise ValueError("Invalid schema format. Must be JSON string or dict.")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON schema: {e}")
        
        # If model is provided, try to extract feature schema
        if model_input is not None:
            schema = self._extract_schema_from_model(model_input, schema)
        
        # Generate dataset
        df = self._generate_dataframe(schema)
        
        result = {
            "dataframe": df,
            "dataset_id": None,
            "file_path": None
        }
        
        # Handle output format
        if output_format == "dataframe":
            # Return dataframe directly (will be available as output port)
            pass
        elif output_format in ["csv", "json", "excel"]:
            # Save to file
            if output_path:
                file_path = Path(output_path)
            else:
                # Generate default path
                dataset_name = schema.get("name", "synthetic_dataset")
                safe_name = "".join(c for c in dataset_name if c.isalnum() or c in (' ', '-', '_')).strip()[:50]
                if not safe_name:
                    safe_name = "synthetic_dataset"
                
                if output_format == "csv":
                    file_path = Path(f"{safe_name}.csv")
                elif output_format == "json":
                    file_path = Path(f"{safe_name}.json")
                elif output_format == "excel":
                    file_path = Path(f"{safe_name}.xlsx")
            
            # Save file
            if output_format == "csv":
                df.to_csv(file_path, index=False)
            elif output_format == "json":
                df.to_json(file_path, orient="records", indent=2)
            elif output_format == "excel":
                df.to_excel(file_path, index=False)
            
            result["file_path"] = str(file_path)
        
        return result
    
    def _extract_schema_from_model(self, model: Any, base_schema: Dict) -> Dict:
        """
        Extract feature schema from a saved model to generate compatible data.
        
        Args:
            model: Saved model object
            base_schema: Base schema to merge with
            
        Returns:
            Updated schema with model-compatible features
        """
        # Try to extract feature names from model
        feature_names = None
        
        # Check common model attributes
        if hasattr(model, "feature_names_in_"):
            feature_names = model.feature_names_in_
        elif hasattr(model, "feature_names"):
            feature_names = model.feature_names
        elif hasattr(model, "n_features_in_"):
            # Generate generic feature names
            n_features = model.n_features_in_
            feature_names = [f"feature_{i+1}" for i in range(n_features)]
        
        if feature_names:
            # Update schema columns based on model features
            columns = []
            for feat_name in feature_names:
                # Check if column already exists in base schema
                existing_col = next(
                    (col for col in base_schema.get("columns", []) if col.get("name") == feat_name),
                    None
                )
                if existing_col:
                    columns.append(existing_col)
                else:
                    # Create default column definition
                    columns.append({
                        "name": feat_name,
                        "type": "random",
                        "distribution": "normal",
                        "mean": 0,
                        "std": 1
                    })
            
            base_schema["columns"] = columns
        
        return base_schema
    
    def _generate_dataframe(self, schema: Dict) -> pd.DataFrame:
        """
        Generate DataFrame based on schema.
        
        Args:
            schema: Dataset schema dictionary
            
        Returns:
            Generated pandas DataFrame
        """
        rows = schema.get("rows", 100)
        columns_def = schema.get("columns", [])
        
        data = {}
        
        for col_def in columns_def:
            col_name = col_def.get("name", "column")
            col_type = col_def.get("type", "random")
            
            if col_type == "sequential":
                start = col_def.get("start", 0)
                step = col_def.get("step", 1)
                data[col_name] = [start + i * step for i in range(rows)]
            
            elif col_type == "random":
                distribution = col_def.get("distribution", "uniform")
                
                if distribution == "normal":
                    mean = col_def.get("mean", 0)
                    std = col_def.get("std", 1)
                    min_val = col_def.get("min")
                    max_val = col_def.get("max")
                    
                    values = np.random.normal(mean, std, rows)
                    if min_val is not None:
                        values = np.maximum(values, min_val)
                    if max_val is not None:
                        values = np.minimum(values, max_val)
                    data[col_name] = values
                
                elif distribution == "uniform":
                    min_val = col_def.get("min", 0)
                    max_val = col_def.get("max", 1)
                    data[col_name] = np.random.uniform(min_val, max_val, rows)
                
                elif distribution == "integer":
                    min_val = col_def.get("min", 0)
                    max_val = col_def.get("max", 100)
                    data[col_name] = np.random.randint(min_val, max_val + 1, rows)
            
            elif col_type == "categorical":
                values = col_def.get("values", [0, 1])
                weights = col_def.get("weights")
                
                if weights and len(weights) == len(values):
                    # Normalize weights
                    weights = np.array(weights)
                    weights = weights / weights.sum()
                    data[col_name] = np.random.choice(values, size=rows, p=weights)
                else:
                    data[col_name] = np.random.choice(values, size=rows)
            
            elif col_type == "date":
                start_date = col_def.get("start_date", "2020-01-01")
                end_date = col_def.get("end_date", "2023-12-31")
                freq = col_def.get("freq", "D")
                
                date_range = pd.date_range(start=start_date, end=end_date, freq=freq)
                if len(date_range) >= rows:
                    data[col_name] = np.random.choice(date_range, size=rows)
                else:
                    # Repeat dates if needed
                    data[col_name] = np.random.choice(date_range, size=rows, replace=True)
            
            elif col_type == "string":
                prefix = col_def.get("prefix", "")
                suffix = col_def.get("suffix", "")
                length = col_def.get("length", 10)
                
                data[col_name] = [
                    f"{prefix}{''.join(np.random.choice(list('abcdefghijklmnopqrstuvwxyz'), length))}{suffix}"
                    for _ in range(rows)
                ]
            
            else:
                # Default: random uniform
                data[col_name] = np.random.uniform(0, 1, rows)
        
        return pd.DataFrame(data)


# ============================================================================
# Alternative: Function-based syntax
# ============================================================================

from ml_builder.core.node_sdk import node, TextArea

@node(name="Generate Synthetic Data", category="Data Generation")
def generate_synthetic_data(
    schema: TextArea(
        default="""{
    "rows": 100,
    "columns": [
        {"name": "x", "type": "random", "distribution": "normal", "mean": 0, "std": 1},
        {"name": "y", "type": "random", "distribution": "normal", "mean": 0, "std": 1}
    ]
}""",
        label="Dataset Schema (JSON)"
    ) = "",
    format: Dropdown(
        options=["csv", "json", "excel", "dataframe"],
        default="dataframe",
        label="Output Format"
    ) = "dataframe"
) -> Output(type="dataframe"):
    """
    Generate synthetic dataset from JSON schema.
    
    This is a simpler function-based version of the synthetic dataset generator.
    """
    import json
    import pandas as pd
    import numpy as np
    
    # Parse schema
    schema_dict = json.loads(schema) if isinstance(schema, str) else schema
    
    # Generate data (simplified version)
    rows = schema_dict.get("rows", 100)
    columns_def = schema_dict.get("columns", [])
    
    data = {}
    for col_def in columns_def:
        col_name = col_def.get("name", "column")
        col_type = col_def.get("type", "random")
        
        if col_type == "random":
            distribution = col_def.get("distribution", "normal")
            if distribution == "normal":
                mean = col_def.get("mean", 0)
                std = col_def.get("std", 1)
                data[col_name] = np.random.normal(mean, std, rows)
            else:
                min_val = col_def.get("min", 0)
                max_val = col_def.get("max", 1)
                data[col_name] = np.random.uniform(min_val, max_val, rows)
        else:
            data[col_name] = np.random.uniform(0, 1, rows)
    
    return pd.DataFrame(data)
