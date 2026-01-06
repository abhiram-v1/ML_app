# Dataset Truncator - Regular Python code (executable code)
# This code works directly in a python_code node

# The 'df' variable is automatically available from connected inputs
# Truncate dataset to 2000 rows maximum
max_rows = 2000

# Truncate to max_rows if dataset has more rows, otherwise keep all rows
result = df.head(max_rows) if len(df) > max_rows else df.copy()

