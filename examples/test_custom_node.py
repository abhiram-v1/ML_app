"""
Test Custom Node Example

A simple test node that demonstrates the new function-based SDK syntax
and tests integration with built-in nodes.

Usage:
1. Copy this code into a python_code node
2. Click "Convert to Node"
3. The node will appear in the "Custom Nodes" category
4. Connect Dataset -> TestCustomNode -> Console
5. Execute pipeline to test
"""

from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown

class TestCustomNode(Node):
    """Test Custom Node - Simple data normalization example."""
    
    __node_name__ = "Test Custom Node"
    __category__ = "Custom Nodes"
    
    # Inputs
    dataframe = Input(type="dataframe", required=True)
    
    # Parameters (UI Controls)
    method = Dropdown(
        options=["standard", "minmax", "robust"],
        default="standard",
        label="Normalization Method"
    )
    scale_factor = Slider(
        min=0.1,
        max=10.0,
        step=0.1,
        default=1.0,
        label="Scale Factor"
    )
    normalize = Checkbox(
        default=True,
        label="Enable Normalization"
    )
    
    # Outputs
    normalized_data = Output(type="dataframe")
    
    def run(self, dataframe, method="standard", scale_factor=1.0, normalize=True):
        """Execute the normalization."""
        import pandas as pd
        import numpy as np
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
        
        if not normalize:
            # Return original data scaled by factor
            return dataframe * scale_factor
        
        # Select scaler based on method
        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        elif method == "robust":
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()
        
        # Fit and transform
        scaled_values = scaler.fit_transform(dataframe)
        
        # Create DataFrame with same index/columns
        normalized_data = pd.DataFrame(
            scaled_values,
            columns=dataframe.columns,
            index=dataframe.index
        )
        
        # Apply scale factor
        normalized_data = normalized_data * scale_factor
        
        return normalized_data

