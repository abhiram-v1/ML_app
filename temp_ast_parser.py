import ast
import sys

def analyze_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source)
    
    classes = []
    functions = []
    
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(f"Class: {node.name} (Lines {node.lineno} - {node.end_lineno})")
        elif isinstance(node, ast.FunctionDef):
            functions.append(f"Function: {node.name} (Lines {node.lineno} - {node.end_lineno})")
            
    print(f"Total top-level classes: {len(classes)}")
    print(f"Total top-level functions: {len(functions)}")
    print("\n--- Classes ---")
    for c in classes:
        print(c)
    print("\n--- Functions ---")
    for f in functions:
        print(f)

if __name__ == "__main__":
    analyze_file(sys.argv[1])
