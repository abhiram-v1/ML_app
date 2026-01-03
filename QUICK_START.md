# Quick Start Guide: Custom Nodes SDK

Get started creating custom nodes in 5 minutes!

## Step 1: Create Your Node File

Create a new Python file (e.g., `my_node.py`):

```python
from ml_builder.core.node_sdk import Node, Input, Output, Slider

class MyFirstNode(Node):
    __node_name__ = "My First Node"
    __category__ = "Custom"
    
    # Define input
    dataframe = Input(type="dataframe", required=True)
    
    # Define output
    result = Output(type="dataframe")
    
    # Define parameter
    multiplier = Slider(min=0.1, max=10.0, step=0.1, default=1.0, label="Multiplier")
    
    def run(self, dataframe, multiplier=1.0):
        # Your logic here
        result = dataframe * multiplier
        return result
```

## Step 2: Register Your Node

In your application initialization code:

```python
from ml_builder.core.node_sdk import register_sdk_node
from ml_builder.core.nodes import NodeRegistry
from my_node import MyFirstNode

registry = NodeRegistry()
register_sdk_node(registry, MyFirstNode)
```

## Step 3: Use It!

1. Run your application
2. The node appears in the "Custom" category
3. Drag it onto the canvas
4. Connect inputs and adjust parameters
5. Execute your pipeline

## That's It! 🎉

Your node is now available in the UI with:
- ✅ Auto-generated slider for the multiplier
- ✅ Input/output ports
- ✅ Connection validation
- ✅ Safe execution

## Next Steps

- **See examples:** Check `examples/` directory
- **Read full docs:** See `CUSTOM_NODES_SDK.md`
- **Learn advanced features:** Multiple outputs, optional inputs, dropdowns, etc.

## Common Patterns

### Multiple Outputs

```python
def run(self, dataframe):
    result1 = process1(dataframe)
    result2 = process2(dataframe)
    return {
        "output1": result1,
        "output2": result2,
    }
```

### Optional Inputs

```python
optional_data = Input(type="dataframe", required=False)

def run(self, dataframe, optional_data=None):
    if optional_data is not None:
        # Use optional data
        pass
    return result
```

### Dropdown Selection

```python
algorithm = Dropdown(
    options=["option1", "option2", "option3"],
    default="option1",
    label="Algorithm"
)

def run(self, dataframe, algorithm="option1"):
    if algorithm == "option1":
        # Do something
        pass
    return result
```

## Need Help?

- Check `CUSTOM_NODES_SDK.md` for detailed documentation
- See `examples/kmeans_clustering_node.py` for a complete example
- Review `examples/simple_scale_node.py` for a minimal example

