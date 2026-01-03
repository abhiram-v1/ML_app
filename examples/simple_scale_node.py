"""
Simple Scale Data Node Example

A minimal example showing the basics of creating a custom node.
This node scales all numeric columns in a DataFrame by a multiplier.

This example demonstrates:
- Single required input
- Single output
- One control (Slider)
- Simple data transformation logic
"""

from ml_builder.core.node_sdk import Node, Input, Output, Slider
import pandas as pd


class ScaleDataNode(Node):
    """
    Scale Data Node
    
    Scales all numeric columns in a DataFrame by a multiplier.
    """
    
    __node_name__ = "Scale Data"
    __category__ = "Data Processing"
    
    # Input
    dataframe = Input(type="dataframe", required=True)
    
    # Output
    scaled_dataframe = Output(type="dataframe")
    
    # Control
    multiplier = Slider(
        min=0.1,
        max=10.0,
        step=0.1,
        default=1.0,
        label="Multiplier"
    )
    
    def run(self, dataframe: pd.DataFrame, multiplier: float = 1.0) -> pd.DataFrame:
        """
        Scale all numeric columns by the multiplier.
        
        Args:
            dataframe: Input DataFrame
            multiplier: Scaling factor (0.1 to 10.0)
            
        Returns:
            DataFrame with scaled numeric columns
        """
        # Validate input
        if dataframe is None or dataframe.empty:
            raise ValueError("DataFrame cannot be None or empty")
        
        # Create copy to avoid modifying original
        result = dataframe.copy()
        
        # Scale all numeric columns
        numeric_cols = result.select_dtypes(include=['number']).columns
        result[numeric_cols] = result[numeric_cols] * multiplier
        
        return result

