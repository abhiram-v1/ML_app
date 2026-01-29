"""
Synthetic Dataset Generator for Stroke Prediction Model

This script generates synthetic data matching the features used in your stroke prediction model.
Based on the features: id, gender, age, hypertension, heart_disease, ever_married, 
work_type, Residence_type, avg_glucose_level, bmi, smoking_status, stroke

Use this node to:
1. Generate test data for your trained model
2. Create prediction datasets
3. Test model performance on synthetic data
"""

from ml_builder.core.node_sdk import Node, Input, Output, Dropdown, TextArea, Slider
import pandas as pd
import numpy as np
import json
from typing import Any, Dict, Optional


class StrokePredictionSyntheticDataset(Node):
    """
    Synthetic Dataset Generator for Stroke Prediction
    
    Generates realistic synthetic data matching stroke prediction model features.
    """
    
    __node_name__ = "Stroke Prediction Synthetic Dataset"
    __category__ = "Data Generation"
    
    # Inputs (optional - can use saved model to generate compatible data)
    model_input = Input(type="model", required=False, label="Saved Model (for compatible schema)")
    
    # Parameters
    num_rows = Slider(
        min=1,
        max=10,
        step=1,
        default=2,
        label="Number of Test Rows"
    )
    
    random_seed = Slider(
        min=0,
        max=9999,
        step=1,
        default=42,
        label="Random Seed"
    )
    
    output_format = Dropdown(
        options=["dataframe", "csv", "json", "excel"],
        default="dataframe",
        label="Output Format"
    )
    
    output_path = Input(
        type="any",
        required=False,
        label="Output Path (optional, for file formats)"
    )
    
    # Advanced: Custom schema override
    custom_schema = TextArea(
        default="",
        label="Custom Schema Override (JSON, optional)",
        placeholder="Leave empty to use default schema, or provide custom JSON..."
    )
    
    # Outputs
    dataframe = Output(type="dataframe", label="Generated DataFrame")
    dataset_id = Output(type="any", label="Dataset ID (if saved to manager)")
    file_path = Output(type="any", label="File Path (if saved to file)")
    
    def run(
        self,
        model_input=None,
        num_rows: int = 1000,
        random_seed: int = 42,
        output_format: str = "dataframe",
        output_path: Optional[str] = None,
        custom_schema: str = ""
    ) -> Dict[str, Any]:
        """
        Generate synthetic stroke prediction dataset.
        
        Args:
            model_input: Optional saved model to extract feature schema from
            num_rows: Number of rows to generate
            random_seed: Random seed for reproducibility
            output_format: Format to output (csv, json, excel, dataframe)
            output_path: Optional file path to save dataset
            custom_schema: Optional JSON schema override
            
        Returns:
            Dictionary with dataframe, dataset_id, and file_path
        """
        # Set random seed
        np.random.seed(random_seed)
        
        # Get schema
        if custom_schema and custom_schema.strip():
            try:
                schema = json.loads(custom_schema)
            except json.JSONDecodeError:
                # Use default if custom schema is invalid
                schema = self._get_default_schema(num_rows)
        else:
            schema = self._get_default_schema(num_rows)
        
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
        if output_format != "dataframe" and output_path:
            file_path = self._save_dataset(df, output_format, output_path, schema.get("name", "stroke_synthetic"))
            result["file_path"] = str(file_path)
        
        return result
    
    def _get_default_schema(self, num_rows: int) -> Dict[str, Any]:
        """Get default schema for stroke prediction features - matches real dataset format."""
        return {
            "name": "Stroke Prediction Test Dataset",
            "rows": num_rows,
            "columns": [
                {
                    "name": "age",
                    "type": "random",
                    "distribution": "integer",
                    "min": 20,
                    "max": 90
                },
                {
                    "name": "hypertension",
                    "type": "categorical",
                    "values": [0, 1],
                    "weights": [0.85, 0.15]
                },
                {
                    "name": "heart_disease",
                    "type": "categorical",
                    "values": [0, 1],
                    "weights": [0.92, 0.08]
                },
                {
                    "name": "avg_glucose_level",
                    "type": "random",
                    "distribution": "normal",
                    "mean": 95,
                    "std": 25,
                    "min": 50,
                    "max": 300
                },
                {
                    "name": "bmi",
                    "type": "random",
                    "distribution": "normal",
                    "mean": 28,
                    "std": 6,
                    "min": 15,
                    "max": 50
                },
                {
                    "name": "smoking_status",
                    "type": "categorical",
                    "values": [0, 1, 2],  # 0=never, 1=formerly, 2=smokes (matching real dataset)
                    "weights": [0.4, 0.3, 0.3]
                },
                {
                    "name": "stroke",
                    "type": "categorical",
                    "values": [0, 1],
                    "weights": [0.95, 0.05]
                }
            ]
        }
    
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
            # Keep only columns that match model features
            model_features = set(feature_names)
            base_columns = {col["name"]: col for col in base_schema.get("columns", [])}
            
            columns = []
            for feat_name in feature_names:
                if feat_name in base_columns:
                    # Use existing column definition
                    columns.append(base_columns[feat_name])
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
        rows = schema.get("rows", 1000)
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
        
        df = pd.DataFrame(data)
        
        # Round numeric columns appropriately to match real dataset format
        if "age" in df.columns:
            df["age"] = df["age"].round(0).astype(int)
        if "avg_glucose_level" in df.columns:
            df["avg_glucose_level"] = df["avg_glucose_level"].round(14)  # Match precision from real dataset
        if "bmi" in df.columns:
            df["bmi"] = df["bmi"].round(14)  # Match precision from real dataset
        
        # Ensure column order matches real dataset: age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status, stroke
        expected_order = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "smoking_status", "stroke"]
        existing_cols = [col for col in expected_order if col in df.columns]
        df = df[existing_cols]
        
        return df
    
    def _save_dataset(self, df: pd.DataFrame, format: str, output_path: Optional[str], default_name: str) -> Path:
        """Save dataset to file."""
        from pathlib import Path
        
        if output_path:
            file_path = Path(output_path)
        else:
            safe_name = "".join(c for c in default_name if c.isalnum() or c in (' ', '-', '_')).strip()[:50]
            if not safe_name:
                safe_name = "synthetic_dataset"
            
            if format == "csv":
                file_path = Path(f"{safe_name}.csv")
            elif format == "json":
                file_path = Path(f"{safe_name}.json")
            elif format == "excel":
                file_path = Path(f"{safe_name}.xlsx")
            else:
                file_path = Path(f"{safe_name}.csv")
        
        # Save file
        if format == "csv":
            df.to_csv(file_path, index=False)
        elif format == "json":
            df.to_json(file_path, orient="records", indent=2)
        elif format == "excel":
            df.to_excel(file_path, index=False)
        
        return file_path


# ============================================================================
# Alternative: Simplified Function-based Version
# ============================================================================

from ml_builder.core.node_sdk import node

@node(name="Stroke Prediction Dataset Generator", category="Data Generation")
def generate_stroke_dataset(
    num_rows: Slider(min=1, max=10, step=1, default=2, label="Number of Test Rows") = 2,
    random_seed: Slider(min=0, max=9999, step=1, default=42, label="Random Seed") = 42,
    output_format: Dropdown(
        options=["dataframe", "csv", "json", "excel"],
        default="dataframe",
        label="Output Format"
    ) = "dataframe"
) -> Output(type="dataframe"):
    """
    Generate synthetic stroke prediction test dataset matching real dataset format.
    
    Features: age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status, stroke
    Matches the exact format of stroke_full_dataset.csv
    """
    import pandas as pd
    import numpy as np
    
    np.random.seed(random_seed)
    
    # Generate data matching real dataset format
    data = {
        "age": np.random.randint(20, 91, num_rows),
        "hypertension": np.random.choice([0, 1], num_rows, p=[0.85, 0.15]),
        "heart_disease": np.random.choice([0, 1], num_rows, p=[0.92, 0.08]),
        "avg_glucose_level": np.round(np.clip(np.random.normal(95, 25, num_rows), 50, 300), 14),
        "bmi": np.round(np.clip(np.random.normal(28, 6, num_rows), 15, 50), 14),
        "smoking_status": np.random.choice([0, 1, 2], num_rows, p=[0.4, 0.3, 0.3]),  # 0=never, 1=formerly, 2=smokes
        "stroke": np.random.choice([0, 1], num_rows, p=[0.95, 0.05])
    }
    
    # Create DataFrame with correct column order
    df = pd.DataFrame(data)
    df = df[["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "smoking_status", "stroke"]]
    
    return df
