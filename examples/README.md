# Custom Node Examples

This directory contains example implementations of custom nodes using the Node SDK.

## Files

### `simple_scale_node.py`
A minimal example showing the basics:
- Single input/output
- One control (Slider)
- Simple data transformation

**Good for:** Learning the basics of the SDK

### `kmeans_clustering_node.py`
A complete example demonstrating:
- Multiple inputs (required and optional)
- Multiple outputs
- Various control types (Slider, Checkbox, Dropdown)
- Input validation
- Error handling
- Complex data processing

**Good for:** Understanding advanced features and best practices

## How to Use

1. **Import the node class:**
   ```python
   from examples.kmeans_clustering_node import KMeansClusteringNode
   ```

2. **Register it in your application:**
   ```python
   from ml_builder.core.node_sdk import register_sdk_node
   from ml_builder.core.nodes import NodeRegistry
   
   registry = NodeRegistry()
   register_sdk_node(registry, KMeansClusteringNode)
   ```

3. **The node will appear in the node palette** in the specified category

## Requirements

- `pandas` - For DataFrame operations
- `numpy` - For numerical operations
- `scikit-learn` - For K-means clustering (only needed for kmeans_clustering_node.py)

## Next Steps

1. Study the examples to understand the SDK patterns
2. Modify the examples to create your own nodes
3. See `CUSTOM_NODES_SDK.md` in the root directory for complete documentation

