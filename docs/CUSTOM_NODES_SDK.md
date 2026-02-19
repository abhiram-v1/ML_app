# Custom Nodes SDK Documentation

## Overview

The Aurora ML Builder Custom Nodes SDK allows you to create custom processing nodes using a simple, declarative Python API. You define your node's inputs, outputs, parameters, and logic, and the system automatically generates the UI, validates connections, and executes your code safely.

## Table of Contents

1. [Key Concepts](#key-concepts)
2. [Getting Started](#getting-started)
3. [SDK Components](#sdk-components)
4. [Complete Example: K-Means Clustering](#complete-example-k-means-clustering)
5. [Code-to-Node Transformation](#code-to-node-transformation)
6. [Advanced Features](#advanced-features)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)

---

## Key Concepts

### Declarative Node Definition

Instead of manually creating UI elements and handling connections, you simply describe:
- **What inputs** your node needs
- **What outputs** it produces
- **What parameters** users can configure
- **What logic** to execute

The SDK handles the rest automatically.

### Core Principles

1. **Declarative**: Describe what you want, not how to build it
2. **Reflection-driven**: Python's `inspect` module extracts metadata from your code
3. **Pure Execution**: Node logic is isolated and sandboxed
4. **Auto-generated UI**: Sliders, dropdowns, and checkboxes are created automatically
5. **Graph-decided Flow**: The graph structure controls execution, not code within nodes

---

## Getting Started

### Step 1: Create a Node Class

Create a Python file (e.g., `my_custom_nodes.py`) and import the SDK:

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown
```

### Step 2: Define Your Node

Subclass `Node` and define your node's metadata and logic:

```python
class MyCustomNode(Node):
    __node_name__ = "My Custom Node"
    __category__ = "Custom"
    
    # Define inputs
    dataframe = Input(type="dataframe", required=True)
    threshold = Input(type="float", required=False)
    
    # Define outputs
    result = Output(type="dataframe")
    
    # Define parameters (controls)
    multiplier = Slider(min=0.1, max=10.0, step=0.1, default=1.0, label="Multiplier")
    use_cache = Checkbox(default=False, label="Use Cache")
    algorithm = Dropdown(options=["option1", "option2", "option3"], default="option1", label="Algorithm")
    
    def run(self, dataframe, threshold=None, multiplier=1.0, use_cache=False, algorithm="option1"):
        # Your logic here
        result = dataframe * multiplier
        return {"result": result}
```

### Step 3: Register Your Node

In your application initialization or node loading code:

```python
from ml_builder.core.node_sdk import register_sdk_node, scan_sdk_directory
from ml_builder.core.nodes import NodeRegistry

# Register a single node
registry = NodeRegistry()
register_sdk_node(registry, MyCustomNode)

# Or scan a directory for all node classes
scan_sdk_directory(registry, Path("path/to/your/nodes"))
```

---

## SDK Components

### Base Node Class

All custom nodes must inherit from `Node`:

```python
class Node:
    __node_name__: str | None = None  # Display name (defaults to class name)
    __category__: str = "Custom"       # Category in node palette
```

### Inputs

Define what data your node receives:

```python
input_name = Input(type="dataframe", required=True)
```

**Types:**
- `"dataframe"` - Pandas DataFrame
- `"float"` - Floating-point number
- `"int"` - Integer
- `"string"` - Text string
- `"dict"` - Dictionary
- `"list"` - List/array

**Parameters:**
- `type` (required): The data type
- `required` (default: `True`): Whether the input must be connected

### Outputs

Define what data your node produces:

```python
output_name = Output(type="dataframe")
```

**Types:** Same as Input types

### Controls (Parameters)

#### Slider

For numeric values with min/max/step:

```python
learning_rate = Slider(
    min=0.001,
    max=1.0,
    step=0.001,
    default=0.01,
    label="Learning Rate"
)
```

**Parameters:**
- `min` (required): Minimum value
- `max` (required): Maximum value
- `step` (default: 1.0): Step size
- `default` (optional): Default value
- `label` (optional): Display label (defaults to attribute name)

#### Checkbox

For boolean values:

```python
normalize = Checkbox(
    default=True,
    label="Normalize Features"
)
```

**Parameters:**
- `default` (default: `False`): Default checked state
- `label` (optional): Display label

#### Dropdown

For selecting from predefined options:

```python
distance_metric = Dropdown(
    options=["euclidean", "manhattan", "cosine"],
    default="euclidean",
    label="Distance Metric"
)
```

**Parameters:**
- `options` (required): List of available options
- `default` (optional): Default selection
- `label` (optional): Display label

### Run Method

The `run()` method contains your node's logic:

```python
def run(self, **kwargs) -> Dict[str, Any] | Any:
    # kwargs contains:
    # - All Input values (by name)
    # - All Control values (by name)
    
    # Process data
    result = process_data(kwargs['dataframe'], kwargs['multiplier'])
    
    # Return outputs
    # Option 1: Dictionary (multiple outputs)
    return {"result": result, "metadata": metadata}
    
    # Option 2: Single value (single output)
    return result
```

**Important:**
- Parameter names must match Input and Control attribute names
- Return value must match declared Outputs
- If single output, can return value directly
- If multiple outputs, must return dictionary

---

## Complete Example: K-Means Clustering

Here's a complete implementation of a K-Means Clustering node with all features:

```python
"""
K-Means Clustering Custom Node

This node performs K-means clustering on a DataFrame.
"""

from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown
from typing import Dict, Any
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np


class KMeansClusteringNode(Node):
    """
    K-Means Clustering Node
    
    Performs K-means clustering on numeric columns of a DataFrame.
    """
    
    __node_name__ = "K-Means Clustering"
    __category__ = "Machine Learning"
    
    # ========== INPUTS ==========
    # Main dataframe input
    dataframe = Input(type="dataframe", required=True)
    
    # Optional: Feature columns to use (if None, uses all numeric columns)
    feature_columns = Input(type="list", required=False)
    
    # ========== OUTPUTS ==========
    # DataFrame with cluster labels added
    clustered_dataframe = Output(type="dataframe")
    
    # Cluster centers
    cluster_centers = Output(type="dataframe")
    
    # Cluster statistics
    cluster_stats = Output(type="dict")
    
    # ========== CONTROLS (Parameters) ==========
    # Number of clusters
    n_clusters = Slider(
        min=2,
        max=20,
        step=1,
        default=3,
        label="Number of Clusters"
    )
    
    # Maximum iterations
    max_iter = Slider(
        min=100,
        max=1000,
        step=50,
        default=300,
        label="Max Iterations"
    )
    
    # Random state for reproducibility
    random_state = Slider(
        min=0,
        max=9999,
        step=1,
        default=42,
        label="Random State"
    )
    
    # Number of initialization runs
    n_init = Slider(
        min=1,
        max=20,
        step=1,
        default=10,
        label="N Initializations"
    )
    
    # Tolerance for convergence
    tolerance = Slider(
        min=0.0001,
        max=0.1,
        step=0.0001,
        default=0.0001,
        label="Tolerance"
    )
    
    # Algorithm selection
    algorithm = Dropdown(
        options=["auto", "full", "elkan"],
        default="auto",
        label="Algorithm"
    )
    
    # Normalize features before clustering
    normalize_features = Checkbox(
        default=True,
        label="Normalize Features"
    )
    
    # Add cluster labels to original dataframe
    add_labels = Checkbox(
        default=True,
        label="Add Cluster Labels"
    )
    
    def run(
        self,
        dataframe: pd.DataFrame,
        feature_columns: list = None,
        n_clusters: int = 3,
        max_iter: int = 300,
        random_state: int = 42,
        n_init: int = 10,
        tolerance: float = 0.0001,
        algorithm: str = "auto",
        normalize_features: bool = True,
        add_labels: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute K-means clustering.
        
        Args:
            dataframe: Input DataFrame
            feature_columns: List of column names to use as features (None = all numeric)
            n_clusters: Number of clusters to create
            max_iter: Maximum iterations
            random_state: Random seed for reproducibility
            n_init: Number of initialization runs
            tolerance: Convergence tolerance
            algorithm: Clustering algorithm
            normalize_features: Whether to normalize features
            add_labels: Whether to add cluster labels to output DataFrame
            
        Returns:
            Dictionary with:
            - clustered_dataframe: DataFrame with cluster labels (if add_labels=True)
            - cluster_centers: DataFrame of cluster centers
            - cluster_stats: Dictionary with statistics
        """
        
        # Validate input
        if dataframe is None or dataframe.empty:
            raise ValueError("Input dataframe is empty")
        
        # Select feature columns
        if feature_columns is None:
            # Use all numeric columns
            numeric_cols = dataframe.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) == 0:
                raise ValueError("No numeric columns found in dataframe")
            feature_columns = numeric_cols
        else:
            # Validate specified columns exist
            missing_cols = set(feature_columns) - set(dataframe.columns)
            if missing_cols:
                raise ValueError(f"Columns not found: {missing_cols}")
        
        # Extract features
        X = dataframe[feature_columns].values
        
        # Handle missing values
        if pd.isna(X).any():
            # Fill with column mean
            X = pd.DataFrame(X, columns=feature_columns).fillna(
                pd.DataFrame(X, columns=feature_columns).mean()
            ).values
        
        # Normalize if requested
        scaler = None
        if normalize_features:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        # Perform K-means clustering
        kmeans = KMeans(
            n_clusters=n_clusters,
            max_iter=max_iter,
            random_state=random_state,
            n_init=n_init,
            tol=tolerance,
            algorithm=algorithm,
        )
        
        cluster_labels = kmeans.fit_predict(X)
        
        # Prepare outputs
        result_df = dataframe.copy()
        
        # Add cluster labels if requested
        if add_labels:
            result_df['cluster'] = cluster_labels
        
        # Create cluster centers DataFrame
        centers = kmeans.cluster_centers_
        if scaler is not None:
            # Inverse transform centers if features were normalized
            centers = scaler.inverse_transform(centers)
        
        centers_df = pd.DataFrame(
            centers,
            columns=feature_columns,
            index=[f"Cluster {i}" for i in range(n_clusters)]
        )
        
        # Calculate cluster statistics
        cluster_stats = {
            "n_clusters": n_clusters,
            "n_samples": len(dataframe),
            "inertia": float(kmeans.inertia_),
            "n_iter": int(kmeans.n_iter_),
            "cluster_sizes": {
                f"Cluster {i}": int(np.sum(cluster_labels == i))
                for i in range(n_clusters)
            },
            "feature_columns": feature_columns,
        }
        
        # Return all outputs
        return {
            "clustered_dataframe": result_df,
            "cluster_centers": centers_df,
            "cluster_stats": cluster_stats,
        }
```

### Using the K-Means Node

1. **Register the node:**
   ```python
   from ml_builder.core.node_sdk import register_sdk_node
   from ml_builder.core.nodes import NodeRegistry
   
   registry = NodeRegistry()
   register_sdk_node(registry, KMeansClusteringNode)
   ```

2. **In the UI:**
   - Drag the "K-Means Clustering" node from the "Machine Learning" category
   - Connect a DataFrame to the `dataframe` input
   - Optionally connect a list of column names to `feature_columns`
   - Adjust parameters using the auto-generated sliders and dropdowns:
     - Number of Clusters: 2-20
     - Max Iterations: 100-1000
     - Random State: 0-9999
     - Algorithm: auto/full/elkan
     - Normalize Features: checkbox
     - Add Cluster Labels: checkbox
   - Connect outputs to other nodes:
     - `clustered_dataframe`: DataFrame with cluster labels
     - `cluster_centers`: Cluster center coordinates
     - `cluster_stats`: Statistics dictionary

---

## Code-to-Node Transformation

### In-Place Node Transformation

The Python Code node transforms **automatically** as you write code! No need to click any buttons or create separate nodes - your code changes are reflected immediately in the node's appearance and behavior.

### How It Works

1. **Add a Python Code node** to your graph
2. **Double-click to open external editor** (VS Code, Cursor, etc.)
3. **Write your code with annotations** - the node updates in real-time:
   - Ports appear based on your `# @input:` and `# @output:` annotations
   - Parameter controls (sliders, checkboxes, dropdowns) appear based on `# @param:` annotations
   - Node name updates based on `# @node_name:` annotation
4. **Save and close** - the node is ready to use!

### Code Analysis

The system automatically detects:

#### Inputs
- `df` or `dataframe` → DataFrame input
- `input` → Generic input
- `inputs` → Dictionary of all inputs

#### Outputs
- `result` variable → Output port
- Modified `df` → DataFrame output

#### Parameters
You can annotate parameters in comments:

```python
# @param: multiplier slider|0.1|10.0|0.1|1.0|Multiplier
multiplier = 1.0

# @param: normalize checkbox|true|Normalize Features
normalize = True

# @param: algorithm dropdown|option1,option2,option3|option1|Algorithm
algorithm = "option1"
```

### Example: Creating a Custom K-Means Node

**Step 1: Add a Python Code node and double-click to open editor**

**Step 2: Write code with annotations:**

```python
# @node_name: K-Means Clustering
# @category: Machine Learning

# ========== INPUTS ==========
# @input: train dataframe true
# @input: test dataframe false

# ========== OUTPUTS ==========
# @output: model model
# @output: predictions dataframe

# ========== PARAMETERS ==========
# @param: n_clusters slider|2|20|1|3|Number of Clusters
n_clusters = 3

# @param: max_iter slider|100|1000|50|300|Max Iterations
max_iter = 300

# @param: random_state slider|0|100|1|42|Random State
random_state = 42

# @param: normalize checkbox|true|Normalize Features
normalize = True

# ========== CODE ==========
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np

# Get training data
X_train = train.select_dtypes(include=[np.number]).values

# Normalize if requested
scaler = None
if normalize:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

# Create and fit model
kmeans = KMeans(n_clusters=n_clusters, max_iter=max_iter, random_state=random_state)
kmeans.fit(X_train)

# Create model output
model = {
    "kmeans": kmeans,
    "scaler": scaler,
    "n_clusters": n_clusters,
}

# Make predictions on test data if provided
if test is not None:
    X_test = test.select_dtypes(include=[np.number]).values
    if scaler:
        X_test = scaler.transform(X_test)
    predictions = test.copy()
    predictions["cluster"] = kmeans.predict(X_test)
else:
    predictions = train.copy()
    predictions["cluster"] = kmeans.labels_
```

**Step 3: Save** - The node automatically shows:
- Train and test input ports
- Model and predictions output ports
- Sliders for n_clusters, max_iter, random_state
- Checkbox for normalize

### Standard ML Node Pattern

For machine learning algorithms, follow this standard pattern:

```python
# @node_name: My Algorithm
# @category: Machine Learning

# Standard ML inputs
# @input: train dataframe true
# @input: test dataframe false

# Standard ML outputs
# @output: model model

# Your parameters
# @param: param1 slider|min|max|step|default|Label

# Your code that creates a 'model' output
```

### Tips for Custom Nodes

1. **Use `train` and `test` inputs** for ML algorithms - this matches the standard pattern
2. **Annotate parameters** - Use `# @param:` comments for UI controls
3. **Set node name** - Use `# @node_name:` comment at the top
4. **Use explicit annotations** - `# @input:` and `# @output:` for clear port definitions
5. **Match variable names** - Output variable names must match `# @output:` names

### Manual Annotations

You can manually specify inputs and outputs:

```python
# @input: custom_input dataframe true
# @output: custom_output dataframe

# Your code using custom_input and setting custom_output
custom_output = custom_input * 2
```

---

## Advanced Features

### Optional Inputs

Inputs can be marked as optional:

```python
optional_data = Input(type="dataframe", required=False)
```

In your `run()` method, check if it's provided:

```python
def run(self, dataframe, optional_data=None):
    if optional_data is not None:
        # Use optional_data
        pass
```

### Multiple Outputs

Return a dictionary with multiple outputs:

```python
def run(self, dataframe):
    result1 = process1(dataframe)
    result2 = process2(dataframe)
    return {
        "output1": result1,
        "output2": result2,
    }
```

### Single Output

If you have only one output, you can return it directly:

```python
def run(self, dataframe):
    result = process(dataframe)
    return result  # Instead of {"result": result}
```

### Type Validation

The SDK automatically validates:
- Input types match connection types
- Required inputs are provided
- Output types match return values
- Control values are within valid ranges

### Error Handling

Raise exceptions for validation errors:

```python
def run(self, dataframe, threshold):
    if dataframe is None:
        raise ValueError("Dataframe cannot be None")
    
    if threshold < 0:
        raise ValueError("Threshold must be non-negative")
    
    # Your logic
    return result
```

---

## Best Practices

### 1. Clear Naming

Use descriptive names for inputs, outputs, and controls:

```python
# Good
customer_dataframe = Input(type="dataframe", required=True)
prediction_result = Output(type="dataframe")
learning_rate = Slider(min=0.001, max=1.0, step=0.001, label="Learning Rate")

# Bad
df = Input(type="dataframe", required=True)
out = Output(type="dataframe")
lr = Slider(min=0.001, max=1.0, step=0.001)
```

### 2. Provide Defaults

Always provide sensible defaults for controls:

```python
# Good
n_clusters = Slider(min=2, max=20, step=1, default=3)

# Bad
n_clusters = Slider(min=2, max=20, step=1)  # No default
```

### 3. Validate Inputs

Always validate inputs in your `run()` method:

```python
def run(self, dataframe, threshold):
    if dataframe is None or dataframe.empty:
        raise ValueError("Dataframe is required and cannot be empty")
    
    if threshold <= 0:
        raise ValueError("Threshold must be positive")
    
    # Process
    return result
```

### 4. Handle Missing Data

Gracefully handle missing values:

```python
def run(self, dataframe):
    # Option 1: Fill missing values
    dataframe = dataframe.fillna(0)
    
    # Option 2: Drop rows with missing values
    dataframe = dataframe.dropna()
    
    # Option 3: Raise error
    if dataframe.isna().any().any():
        raise ValueError("Dataframe contains missing values")
    
    return result
```

### 5. Document Your Node

Add docstrings to explain what your node does:

```python
class MyNode(Node):
    """
    My Custom Node
    
    This node performs [description of what it does].
    
    Inputs:
        dataframe: The input DataFrame
        threshold: Optional threshold value
        
    Outputs:
        result: The processed DataFrame
        
    Parameters:
        multiplier: Multiplier value (0.1 to 10.0)
        use_cache: Whether to use caching
    """
    # ...
```

### 6. Use Appropriate Types

Choose the right type for inputs and outputs:

```python
# For DataFrames
dataframe = Input(type="dataframe")

# For single values
threshold = Input(type="float")
count = Input(type="int")
name = Input(type="string")

# For collections
columns = Input(type="list")
config = Input(type="dict")
```

### 7. Keep Logic Pure

Avoid side effects in your `run()` method:

```python
# Good - Pure function
def run(self, dataframe):
    result = dataframe * 2
    return result

# Bad - Side effects
def run(self, dataframe):
    global_cache['last_result'] = dataframe  # Don't do this
    dataframe.to_csv('output.csv')  # Don't do this
    return result
```

---

## Troubleshooting

### Node Not Appearing in Palette

**Problem:** Your node doesn't show up in the node palette.

**Solutions:**
1. Ensure you've registered the node: `register_sdk_node(registry, YourNodeClass)`
2. Check that your class inherits from `Node`
3. Verify `__node_name__` is set
4. Check console for registration errors

### Type Mismatch Errors

**Problem:** "PortTypeMismatchError" when connecting nodes.

**Solutions:**
1. Ensure input/output types match:
   ```python
   # Source node
   result = Output(type="dataframe")
   
   # Target node
   dataframe = Input(type="dataframe")  # Must match!
   ```
2. Check that you're connecting the right ports

### Control Values Not Updating

**Problem:** Slider/dropdown changes don't affect execution.

**Solutions:**
1. Ensure control name matches `run()` parameter name:
   ```python
   multiplier = Slider(...)  # Control name
   
   def run(self, multiplier):  # Parameter name must match
       ...
   ```
2. Check that control is not marked as `required=False` incorrectly

### Execution Errors

**Problem:** Node execution fails with errors.

**Solutions:**
1. Check console for detailed error messages
2. Validate inputs in your `run()` method
3. Handle edge cases (empty DataFrames, None values, etc.)
4. Use try/except for robust error handling:
   ```python
   def run(self, dataframe):
       try:
           result = process(dataframe)
           return result
       except Exception as e:
           raise ValueError(f"Processing failed: {e}")
   ```

### UI Not Generating

**Problem:** Controls don't appear in the node UI.

**Solutions:**
1. Ensure controls are class attributes (not instance attributes)
2. Check that control types are correct (`Slider`, `Checkbox`, `Dropdown`)
3. Verify `PROPERTY_SCHEMAS` is being populated (check console logs)

---

## Example: Simple Data Transformation Node

Here's a simpler example to get started:

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider

class ScaleDataNode(Node):
    """Scale numeric columns by a multiplier."""
    
    __node_name__ = "Scale Data"
    __category__ = "Data Processing"
    
    # Inputs
    dataframe = Input(type="dataframe", required=True)
    
    # Outputs
    scaled_dataframe = Output(type="dataframe")
    
    # Controls
    multiplier = Slider(min=0.1, max=10.0, step=0.1, default=1.0, label="Multiplier")
    
    def run(self, dataframe, multiplier=1.0):
        """Scale all numeric columns by multiplier."""
        result = dataframe.copy()
        numeric_cols = result.select_dtypes(include=['number']).columns
        result[numeric_cols] = result[numeric_cols] * multiplier
        return result
```

---

## Summary

The Custom Nodes SDK provides a powerful, declarative way to create custom processing nodes:

1. **Inherit from `Node`** - Base class for all custom nodes
2. **Define Inputs** - What data your node receives
3. **Define Outputs** - What data your node produces
4. **Define Controls** - User-configurable parameters (Sliders, Checkboxes, Dropdowns)
5. **Implement `run()`** - Your processing logic
6. **Register the node** - Make it available in the UI

The SDK handles UI generation, connection validation, and safe execution automatically, letting you focus on your algorithm logic.

For more examples and advanced usage, see the `examples/` directory in the repository.

