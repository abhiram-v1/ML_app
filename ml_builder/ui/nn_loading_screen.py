"""
Minimal Neural Network Loading Screen.
A simple, clean loading indicator that appears during neural network training.
"""

from PySide6.QtCore import Qt, Signal, QTimer, QPropertyAnimation, QEasingCurve
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QFrame, QGraphicsDropShadowEffect, QApplication
)
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QBrush


class SpinnerWidget(QFrame):
    """A minimal spinning loader widget."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(48, 48)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._rotate)
        self._timer.start(30)  # ~33fps
        
    def _rotate(self):
        self._angle = (self._angle + 8) % 360
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Center and rotate
        center = self.rect().center()
        painter.translate(center)
        painter.rotate(self._angle)
        
        # Draw arc segments with gradient opacity
        radius = 18
        pen_width = 4
        
        for i in range(8):
            opacity = 0.15 + (i * 0.11)  # Gradient from 0.15 to 1.0
            color = QColor(76, 175, 80)  # Green (#4CAF50)
            color.setAlphaF(opacity)
            
            pen = QPen(color, pen_width, Qt.SolidLine, Qt.RoundCap)
            painter.setPen(pen)
            
            # Draw small arc segment
            angle = i * 45 * 16  # QT uses 1/16th of a degree
            span = 30 * 16
            painter.drawArc(-radius, -radius, radius * 2, radius * 2, angle, span)
        
        painter.end()
        
    def stop(self):
        self._timer.stop()


class NNLoadingScreen(QDialog):
    """A minimal loading screen for neural network training."""
    
    training_cancelled = Signal()
    
    def __init__(self, parent=None, epochs: int = 100):
        super().__init__(parent)
        self.epochs = epochs
        self._start_time = None
        self._is_complete = False
        
        self.setWindowTitle("Training")
        self.setModal(False)  # Non-blocking
        self.setFixedSize(320, 180)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        self._setup_ui()
        
    def _setup_ui(self):
        """Create the minimal UI."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        
        # Main frame with shadow
        self.frame = QFrame()
        self.frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2d2d30, stop:1 #252526);
                border-radius: 10px;
                border: 1px solid #3e3e42;
            }
        """)
        
        # Shadow effect
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(25)
        shadow.setColor(QColor(0, 0, 0, 120))
        shadow.setOffset(0, 6)
        self.frame.setGraphicsEffect(shadow)
        
        frame_layout = QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(20, 20, 20, 20)
        frame_layout.setSpacing(16)
        
        # Top row: Spinner + Title
        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        
        self.spinner = SpinnerWidget()
        top_row.addWidget(self.spinner)
        
        title_layout = QVBoxLayout()
        title_layout.setSpacing(4)
        
        self.title_label = QLabel("Training Neural Network")
        self.title_label.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.title_label.setStyleSheet("color: #ffffff; background: transparent;")
        title_layout.addWidget(self.title_label)
        
        self.status_label = QLabel("Initializing...")
        self.status_label.setFont(QFont("Segoe UI", 10))
        self.status_label.setStyleSheet("color: #888888; background: transparent;")
        title_layout.addWidget(self.status_label)
        
        top_row.addLayout(title_layout)
        top_row.addStretch()
        
        frame_layout.addLayout(top_row)
        
        # Metrics row
        metrics_layout = QHBoxLayout()
        metrics_layout.setSpacing(24)
        
        # Epochs display
        epochs_layout = QVBoxLayout()
        epochs_layout.setSpacing(2)
        
        epochs_title = QLabel("EPOCHS")
        epochs_title.setFont(QFont("Segoe UI", 8, QFont.Bold))
        epochs_title.setStyleSheet("color: #666666; background: transparent; letter-spacing: 1px;")
        epochs_layout.addWidget(epochs_title)
        
        self.epochs_value = QLabel(f"0 / {self.epochs}")
        self.epochs_value.setFont(QFont("Segoe UI Semibold", 16))
        self.epochs_value.setStyleSheet("color: #4CAF50; background: transparent;")
        epochs_layout.addWidget(self.epochs_value)
        
        metrics_layout.addLayout(epochs_layout)
        
        # ETA display
        eta_layout = QVBoxLayout()
        eta_layout.setSpacing(2)
        
        eta_title = QLabel("ETA")
        eta_title.setFont(QFont("Segoe UI", 8, QFont.Bold))
        eta_title.setStyleSheet("color: #666666; background: transparent; letter-spacing: 1px;")
        eta_layout.addWidget(eta_title)
        
        self.eta_value = QLabel("Estimating...")
        self.eta_value.setFont(QFont("Segoe UI Semibold", 16))
        self.eta_value.setStyleSheet("color: #2196F3; background: transparent;")
        eta_layout.addWidget(self.eta_value)
        
        metrics_layout.addLayout(eta_layout)
        metrics_layout.addStretch()
        
        frame_layout.addLayout(metrics_layout)
        
        main_layout.addWidget(self.frame)
        
    def update_progress(self, epoch: int, eta_seconds: float = None, loss: float = None, accuracy: float = None):
        """Update the progress display."""
        self.epochs_value.setText(f"{epoch} / {self.epochs}")
        
        if epoch > 0:
            self.status_label.setText(f"Training in progress...")
        
        if eta_seconds is not None:
            if eta_seconds <= 0:
                eta_text = "Almost done"
            elif eta_seconds < 60:
                eta_text = f"{int(eta_seconds)}s"
            elif eta_seconds < 3600:
                mins = int(eta_seconds // 60)
                secs = int(eta_seconds % 60)
                eta_text = f"{mins}m {secs}s"
            else:
                hours = int(eta_seconds // 3600)
                mins = int((eta_seconds % 3600) // 60)
                eta_text = f"{hours}h {mins}m"
            self.eta_value.setText(eta_text)
        
        # Keep UI responsive
        QApplication.processEvents()
        
    def set_complete(self, success: bool = True):
        """Mark training as complete."""
        self._is_complete = True
        self.spinner.stop()
        
        if success:
            self.title_label.setText("Training Complete")
            self.title_label.setStyleSheet("color: #4CAF50; background: transparent;")
            self.status_label.setText("Neural network trained successfully")
            self.status_label.setStyleSheet("color: #888888; background: transparent;")
            self.epochs_value.setText(f"{self.epochs} / {self.epochs}")
            self.eta_value.setText("Done")
            self.eta_value.setStyleSheet("color: #4CAF50; background: transparent;")
        else:
            self.title_label.setText("Training Failed")
            self.title_label.setStyleSheet("color: #f44336; background: transparent;")
            self.status_label.setText("An error occurred during training")
            self.eta_value.setText("—")
            
        # Auto-close after delay
        QTimer.singleShot(1500, self.close)
        
    def mousePressEvent(self, event):
        """Allow dragging the dialog."""
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            
    def mouseMoveEvent(self, event):
        """Handle dialog dragging."""
        if event.buttons() == Qt.LeftButton and hasattr(self, '_drag_pos'):
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()


def create_nn_loading_screen(parent=None, epochs: int = 100) -> NNLoadingScreen:
    """Factory function to create a loading screen for neural network training."""
    screen = NNLoadingScreen(parent, epochs)
    return screen
