"""Test full function-based SDK execution"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_builder.core.node_sdk.code_to_node import analyze_code_to_node

# Test function-based syntax
code = '''
from ml_builder.core.node_sdk import node, Input, Output, Slider

@node(name="Data Multiplier", category="Custom")
def multiply_data(
    df: Input(type="dataframe"),
    factor: Slider(min=0.1, max=10.0, default=2.0)
) -> Output(type="dataframe"):
    return df * factor
'''

try:
    class_code, metadata = analyze_code_to_node(code)
    print("✅ Code generation works!")
    print(f"   Node name: {metadata.get('node_name')}")
    print(f"   Inputs: {list(metadata.get('inputs', {}).keys())}")
    print(f"   Outputs: {list(metadata.get('outputs', {}).keys())}")
    print(f"\nGenerated class code:\n{class_code[:500]}...")
except Exception as e:
    print(f"❌ Failed: {e}")
    import traceback
    traceback.print_exc()
