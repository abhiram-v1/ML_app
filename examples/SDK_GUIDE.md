# SDK Node System Guide

This guide explains how to create custom nodes using the SDK system in Aurora ML Builder.

## What is the SDK System?

The SDK (Software Development Kit) system allows you to create custom nodes by writing Python code using a clean, function-based syntax. Instead of using comment annotations, you define nodes using proper Python classes and functions.

## Writing SDK Nodes

There are two ways to define SDK nodes:

### Method 1: Class-Based Syntax (Recommended)

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown

class MyCustomNode(Node):
    """My Custom Node - Processes data with normalization."""
    
    __node_name__ = "My Custom Node"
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
    result = Output(type="dataframe")
    
    def run(self, dataframe, method="standard", scale_factor=1.0, normalize=True):
        """Execute the node logic."""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
        
        if not normalize:
            return dataframe * scale_factor
        
        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        else:
            scaler = RobustScaler()
        
        scaled = scaler.fit_transform(dataframe)
        return pd.DataFrame(scaled, columns=dataframe.columns, index=dataframe.index) * scale_factor
```

### Method 2: Function-Based Syntax

```python
from ml_builder.core.node_sdk import node, Input, Output, Slider

@node(name="Data Normalizer", category="Custom Nodes")
def normalize_data(
    data: Input(type="dataframe"),
    factor: Slider(min=0.1, max=10.0, default=1.0) = 1.0
) -> Output(type="dataframe"):
    """Normalize data with a scale factor."""
    return data * factor
```

**Note:** Class-based syntax is recommended as it's clearer and more flexible.

## Components Explained

### Node Metadata

```python
__node_name__ = "My Custom Node"  # Display name in the node palette
__category__ = "Custom Nodes"      # Category where node appears
```

### Inputs

Inputs define what data your node receives from connected nodes.

```python
dataframe = Input(type="dataframe", required=True)
```

**Parameters:**
- `type`: Data type ("dataframe", "any", "model", etc.)
- `required`: Whether the input is required (default: True)
- `label`: Optional display label (defaults to attribute name)

**Common types:**
- `"dataframe"` - Pandas DataFrame
- `"any"` - Any data type
- `"model"` - ML model object

### Outputs

Outputs define what data your node produces.

```python
result = Output(type="dataframe")
```

**Parameters:**
- `type`: Data type your node produces
- `label`: Optional display label

### Parameters (UI Controls)

Parameters create UI controls in the properties panel.

#### Slider

Creates a slider control for numeric input.

```python
scale_factor = Slider(
    min=0.1,           # Minimum value
    max=10.0,          # Maximum value
    step=0.1,          # Step size
    default=1.0,       # Default value
    label="Scale Factor"  # Display label
)
```

#### Checkbox

Creates a checkbox for boolean input.

```python
normalize = Checkbox(
    default=True,           # Default value (True/False)
    label="Normalize Data"  # Display label
)
```

#### Dropdown

Creates a dropdown menu for selecting from options.

```python
method = Dropdown(
    options=["standard", "minmax", "robust"],  # List of options
    default="standard",                         # Default selection
    label="Normalization Method"                # Display label
)
```

### Run Method

The `run()` method contains your node's logic. It receives:
- Input values (from connected nodes)
- Parameter values (from UI controls)

**Single Output:**
```python
def run(self, dataframe, scale_factor=1.0):
    result = dataframe * scale_factor
    return result  # Return the value directly
```

**Multiple Outputs:**
```python
def run(self, dataframe):
    processed = dataframe * 2
    metadata = {"rows": len(processed)}
    return {
        "processed": processed,
        "metadata": metadata
    }
```

## Using SDK Nodes in the App

### Step 1: Create a Python Code Node

1. Add a "Python Code" node to your pipeline
2. Open the code editor (double-click the node or use "Open Code Editor" button)

### Step 2: Write Your SDK Node Code

Paste your SDK node code into the editor. Use the class-based syntax:

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider

class DataMultiplier(Node):
    __node_name__ = "Data Multiplier"
    __category__ = "Custom Nodes"
    
    dataframe = Input(type="dataframe", required=True)
    multiplier = Slider(min=0.1, max=10.0, step=0.1, default=2.0, label="Multiplier")
    
    result = Output(type="dataframe")
    
    def run(self, dataframe, multiplier=2.0):
        return dataframe * multiplier
```

### Step 3: Convert to Node

1. Click the "Convert to Node" button in the code editor
2. Enter a name for your node (or keep the default)
3. Check "Save to Custom Nodes category (Persistent)" if you want it to persist across restarts
4. Click OK

### Step 4: Use Your Custom Node

1. Your custom node now appears in the node palette under "Custom Nodes"
2. Add it to your pipeline like any other node
3. Connect inputs from other nodes
4. Configure parameters in the properties panel
5. Connect outputs to other nodes

## Complete Example

Here's a complete example that normalizes data:

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class DataNormalizer(Node):
    """Normalize data using various scaling methods."""
    
    __node_name__ = "Data Normalizer"
    __category__ = "Custom Nodes"
    
    # Input
    dataframe = Input(type="dataframe", required=True)
    
    # Parameters
    method = Dropdown(
        options=["standard", "minmax", "robust"],
        default="standard",
        label="Normalization Method"
    )
    
    scale_factor = Slider(
        min=0.1,
        max=5.0,
        step=0.1,
        default=1.0,
        label="Scale Factor"
    )
    
    enabled = Checkbox(
        default=True,
        label="Enable Normalization"
    )
    
    # Output
    normalized = Output(type="dataframe")
    
    def run(self, dataframe, method="standard", scale_factor=1.0, enabled=True):
        """Normalize the input dataframe."""
        if not enabled:
            return dataframe
        
        # Select scaler
        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        else:
            scaler = RobustScaler()
        
        # Normalize
        scaled = scaler.fit_transform(dataframe)
        
        # Create DataFrame with same structure
        result = pd.DataFrame(
            scaled,
            columns=dataframe.columns,
            index=dataframe.index
        )
        
        # Apply scale factor
        return result * scale_factor
```

## Connecting to Built-in Nodes

Custom nodes work seamlessly with built-in nodes:

1. **Dataset → Custom Node → Console**
   - Connect Dataset output to your custom node's input
   - Connect custom node output to Console input
   - Execute pipeline to see results

2. **Dataset → Custom Node → ML Node**
   - Process data with custom node
   - Feed processed data to ML algorithms
   - Train models on processed data

3. **Multiple Custom Nodes**
   - Chain custom nodes together
   - Build complex processing pipelines
   - Reuse nodes across different pipelines

## Best Practices

1. **Use descriptive names**: Choose clear names for your node and parameters
2. **Add docstrings**: Document what your node does
3. **Handle edge cases**: Check for empty data, invalid values, etc.
4. **Return proper types**: Ensure outputs match declared types
5. **Keep it simple**: Break complex logic into multiple nodes if needed

## Common Patterns

### Data Processing

```python
class DataProcessor(Node):
    dataframe = Input(type="dataframe", required=True)
    result = Output(type="dataframe")
    
    def run(self, dataframe):
        # Process data
        processed = dataframe.dropna()
        return processed
```

### Feature Engineering

```python
class FeatureEngineer(Node):
    train = Input(type="dataframe", required=True)
    test = Input(type="dataframe", required=False)
    
    processed_train = Output(type="dataframe")
    processed_test = Output(type="dataframe")
    
    def run(self, train, test=None):
        # Feature engineering logic
        train_processed = train * 2
        test_processed = test * 2 if test is not None else None
        
        if test_processed is not None:
            return {
                "processed_train": train_processed,
                "processed_test": test_processed
            }
        return {"processed_train": train_processed}
```

### Model Wrapper

```python
class CustomModel(Node):
    train = Input(type="dataframe", required=True)
    n_estimators = Slider(min=10, max=200, step=10, default=100)
    
    model = Output(type="model")
    
    def run(self, train, n_estimators=100):
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=n_estimators)
        model.fit(train.drop(columns=['target']), train['target'])
        return model
```

## Troubleshooting

**Node doesn't appear in palette:**
- Check for syntax errors in your code
- Ensure you clicked "Convert to Node" successfully
- Look in "Custom Nodes" category

**Execution errors:**
- Check that inputs are properly connected
- Verify parameter types match expected values
- Ensure your code handles edge cases (None, empty data, etc.)

**UI controls not showing:**
- Make sure parameters use Slider, Checkbox, or Dropdown classes
- Check that property schemas were generated (restart app if needed)

**Connection errors:**
- Verify input/output types match
- Check that required inputs are connected
- Ensure output types match what downstream nodes expect

## Examples

See `test_sdk_system.py` in this folder for a complete working example that:
- Creates SDK node classes
- Converts them to NodeDefinitions  
- Executes them with dummy data
- Verifies outputs integrate correctly with built-in nodes

Run the test with:
```bash
python examples/test_sdk_system.py
```
