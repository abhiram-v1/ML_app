# New Function-Based SDK Syntax

The SDK node system has been redesigned to use proper Python functions and classes instead of comment annotations. This makes node definitions more professional, type-safe, and easier to understand.

## Two Syntax Styles

### Style 1: Class-Based (Recommended)

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown

class MyCustomNode(Node):
    """My Custom Node - Class-based definition."""
    
    __node_name__ = "My Custom Node"
    __category__ = "Machine Learning"
    
    # Inputs
    train = Input(type="dataframe", required=True)
    test = Input(type="dataframe", required=False)
    
    # Parameters (UI Controls)
    n_clusters = Slider(min=2, max=20, step=1, default=3, label="Number of Clusters")
    normalize = Checkbox(default=True, label="Normalize Features")
    algorithm = Dropdown(
        options=["auto", "full", "elkan"],
        default="auto",
        label="Algorithm"
    )
    
    # Outputs
    model = Output(type="model")
    predictions = Output(type="any")
    
    def run(self, train, test=None, n_clusters=3, normalize=True, algorithm="auto"):
        """Execute the node's logic."""
        from sklearn.cluster import KMeans
        
        model = KMeans(n_clusters=n_clusters, algorithm=algorithm)
        model.fit(train)
        
        predictions = model.predict(test) if test is not None else model.predict(train)
        
        return {
            "model": model,
            "predictions": predictions
        }
```

### Style 2: Function-Based (Alternative)

```python
from ml_builder.core.node_sdk import node, Input, Output, Slider

@node(name="Data Normalizer", category="Data Preprocessing")
def normalize_data(
    data: Input(type="dataframe"),
    method: Dropdown(
        options=["standard", "minmax", "robust"],
        default="standard",
        label="Normalization Method"
    ) = "standard"
) -> Output(type="dataframe"):
    """Normalize data using specified method."""
    from sklearn.preprocessing import StandardScaler
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    return pd.DataFrame(scaled_data, columns=data.columns, index=data.index)
```

## Key Benefits

1. **Type Safety**: Use Python's type annotations instead of string-based comments
2. **IDE Support**: Full autocomplete and type checking in modern IDEs
3. **Professional**: Looks like real Python code, not a DSL
4. **Maintainable**: Easier to read, understand, and modify
5. **Backward Compatible**: Old comment-based syntax still works

## Available Types

### Inputs
```python
train = Input(type="dataframe", required=True)
test = Input(type="dataframe", required=False)
```

### Outputs
```python
model = Output(type="model")
result = Output(type="dataframe")
```

### Parameters (UI Controls)

#### Slider
```python
n_clusters = Slider(
    min=2,
    max=20,
    step=1,
    default=3,
    label="Number of Clusters"
)
```

#### Checkbox
```python
normalize = Checkbox(
    default=True,
    label="Normalize Features"
)
```

#### Dropdown
```python
algorithm = Dropdown(
    options=["auto", "full", "elkan"],
    default="auto",
    label="Algorithm"
)
```

## Migration from Old Syntax

### Old Comment-Based Syntax (Still Supported)
```python
# @node_name: My Custom Node
# @category: Machine Learning
# @input: train dataframe true
# @input: test dataframe false
# @output: model model
# @param: n_clusters slider|2|20|1|3|Number of Clusters

from sklearn.cluster import KMeans
model = KMeans(n_clusters=n_clusters)
model.fit(train)
result = model
```

### New Class-Based Syntax (Recommended)
```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider

class MyCustomNode(Node):
    __node_name__ = "My Custom Node"
    __category__ = "Machine Learning"
    
    train = Input(type="dataframe", required=True)
    test = Input(type="dataframe", required=False)
    n_clusters = Slider(min=2, max=20, step=1, default=3, label="Number of Clusters")
    
    model = Output(type="model")
    
    def run(self, train, test=None, n_clusters=3):
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=n_clusters)
        model.fit(train)
        return model
```

## How It Works

1. **Parsing**: The system first tries to parse your code as a function/class definition
2. **Extraction**: It extracts inputs, outputs, parameters, and the code body
3. **Generation**: It generates a proper SDK node class from your definition
4. **Registration**: The node is registered and available in the node palette

## Backward Compatibility

The old comment-based syntax (`# @input:`, `# @output:`, `# @param:`) is still fully supported. The parser will:
1. First try to parse as function/class-based syntax
2. If that fails, fall back to comment-based parsing
3. This ensures existing nodes continue to work

## Examples

See `examples/new_sdk_syntax_example.py` for complete examples of both syntax styles.

