
import sys
from PySide6.QtWidgets import QApplication, QColorDialog
from PySide6.QtGui import QColor
from ml_builder.ui.color_picker import ModernColorDialog

def main():
    app = QApplication(sys.argv)
    
    # Test with a default color
    initial = QColor("#ff5722")
    print(f"Opening dialog with initial color: {initial.name()}")
    
    # Static method usage
    color = ModernColorDialog.getColor(initial, title="Test Modern Color Picker")
    
    if color.isValid():
        print(f"Selected color: {color.name()}")
    else:
        print("Cancelled")

if __name__ == "__main__":
    main()
