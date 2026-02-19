# Synthetic Dataset Generator Guide

The Synthetic Dataset Generator node allows you to create synthetic datasets for testing models, creating training data, or generating sample data that matches your saved model's schema.

## Features

- **JSON Schema Definition**: Define dataset structure using a simple JSON format
- **Multiple Output Formats**: Export as CSV, JSON, Excel, or use directly as DataFrame
- **Model-Compatible Generation**: Automatically extract feature schema from saved models
- **Various Data Types**: Support for random, sequential, categorical, date, and string data
- **Reproducible**: Set random seed for consistent results

## Usage

### Method 1: Using the Custom Node Editor

1. Create a new **Python Code** node in your pipeline
2. Copy the code from `synthetic_dataset_node.py` (either the class-based or function-based version)
3. Paste it into the code editor
4. The node will automatically parse and create the UI with:
   - Dataset Schema (TextArea) - JSON definition
   - Output Format (Dropdown) - Choose format
   - Optional: Output Path, Random Seed, Model Input

### Method 2: Direct JSON Schema

You can also use the node by providing a JSON schema directly. Here's the format:

```json
{
    "name": "Synthetic Customer Data",
    "rows": 1000,
    "columns": [
        {
            "name": "customer_id",
            "type": "sequential",
            "start": 1,
            "step": 1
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
        },
        {
            "name": "purchase_date",
            "type": "date",
            "start_date": "2020-01-01",
            "end_date": "2023-12-31",
            "freq": "D"
        },
        {
            "name": "customer_code",
            "type": "string",
            "prefix": "CUST-",
            "suffix": "",
            "length": 8
        }
    ]
}
```

## Column Types

### Sequential
Generates sequential numbers.

```json
{
    "name": "id",
    "type": "sequential",
    "start": 1,
    "step": 1
}
```

### Random (Normal Distribution)
Generates normally distributed random numbers.

```json
{
    "name": "age",
    "type": "random",
    "distribution": "normal",
    "mean": 35,
    "std": 10,
    "min": 18,    // Optional: clamp minimum
    "max": 80     // Optional: clamp maximum
}
```

### Random (Uniform Distribution)
Generates uniformly distributed random numbers.

```json
{
    "name": "price",
    "type": "random",
    "distribution": "uniform",
    "min": 0,
    "max": 100
}
```

### Random (Integer)
Generates random integers.

```json
{
    "name": "quantity",
    "type": "random",
    "distribution": "integer",
    "min": 1,
    "max": 100
}
```

### Categorical
Generates categorical values with optional weights.

```json
{
    "name": "category",
    "type": "categorical",
    "values": ["A", "B", "C"],
    "weights": [0.5, 0.3, 0.2]  // Optional: probability weights
}
```

### Date
Generates random dates from a range.

```json
{
    "name": "purchase_date",
    "type": "date",
    "start_date": "2020-01-01",
    "end_date": "2023-12-31",
    "freq": "D"  // D=daily, W=weekly, M=monthly, etc.
}
```

### String
Generates random strings.

```json
{
    "name": "code",
    "type": "string",
    "prefix": "CUST-",
    "suffix": "",
    "length": 8
}
```

## Using with Saved Models

The node can automatically extract feature schema from saved models:

1. Connect a **Saved Model** node output to the **Model Input** port
2. The node will automatically detect feature names and generate compatible data
3. You can still customize the schema in the JSON editor

## Output Formats

- **dataframe**: Returns DataFrame directly (default) - can be connected to other nodes
- **csv**: Saves as CSV file
- **json**: Saves as JSON file (records format)
- **excel**: Saves as Excel file (.xlsx)

## Example: Creating Test Data for a Model

```python
# 1. Load your saved model
# 2. Create a Synthetic Dataset Generator node
# 3. Connect model output to the node's model_input port
# 4. Set output_format to "dataframe"
# 5. Connect the dataframe output to a Predict node
# 6. Run the pipeline to generate predictions on synthetic data
```

## Example: Generating Training Data

```json
{
    "name": "Training Dataset",
    "rows": 5000,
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
        },
        {
            "name": "target",
            "type": "categorical",
            "values": [0, 1],
            "weights": [0.6, 0.4]
        }
    ]
}
```

## Tips

- Use **random_seed** for reproducible datasets
- For model compatibility, always connect the model first, then customize
- Use **weights** in categorical columns to control class distribution
- Set **min/max** on normal distributions to prevent unrealistic values
- Use **sequential** type for IDs or indices
- Use **date** type for time-series data

## Integration with Pipeline

The synthetic dataset generator integrates seamlessly:

1. **Generate → Train**: Create synthetic data and train a model
2. **Model → Generate → Predict**: Extract schema from model, generate compatible data, make predictions
3. **Generate → Save**: Create dataset and save to file for later use
4. **Generate → Analyze**: Create data and analyze with profiler nodes
