"""
Training Progress Dialog - Shows training progress for Neural Network nodes.
"""

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QProgressBar, QFrame, QGraphicsDropShadowEffect, QApplication
)
from PySide6.QtGui import QColor, QFont


class TrainingProgressDialog(QDialog):
    """A modern dialog showing neural network training progress."""
    
    training_cancelled = Signal()
    
    def __init__(self, parent=None, total_epochs: int = 100):
        super().__init__(parent)
        self.total_epochs = total_epochs
        self.current_epoch = 0
        self.is_cancelled = False
        
        self.setWindowTitle("Training Neural Network")
        self.setModal(True)
        self.setFixedSize(450, 280)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        self._setup_ui()
        
    def _setup_ui(self):
        """Create the modern training dialog UI."""
        # Main container with shadow
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        # Dialog frame
        self.frame = QFrame()
        self.frame.setObjectName("trainingFrame")
        self.frame.setStyleSheet("""
            #trainingFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2a2a2a, stop:1 #1e1e1e);
                border-radius: 12px;
                border: 1px solid #3a3a3a;
            }
        """)
        
        # Add shadow effect
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(30)
        shadow.setColor(QColor(0, 0, 0, 150))
        shadow.setOffset(0, 8)
        self.frame.setGraphicsEffect(shadow)
        
        frame_layout = QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(25, 25, 25, 25)
        frame_layout.setSpacing(15)
        
        # Title
        title = QLabel("Training Neural Network")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title.setStyleSheet("color: #ffffff; background: transparent;")
        title.setAlignment(Qt.AlignCenter)
        frame_layout.addWidget(title)
        
        # Status label
        self.status_label = QLabel("Initializing...")
        self.status_label.setFont(QFont("Segoe UI", 11))
        self.status_label.setStyleSheet("color: #a0a0a0; background: transparent;")
        self.status_label.setAlignment(Qt.AlignCenter)
        frame_layout.addWidget(self.status_label)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, self.total_epochs)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Epoch %v / %m")
        self.progress_bar.setFixedHeight(25)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 8px;
                background: #1a1a1a;
                text-align: center;
                color: #ffffff;
                font-weight: bold;
            }
            QProgressBar::chunk {
                border-radius: 8px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4CAF50, stop:0.5 #8BC34A, stop:1 #CDDC39);
            }
        """)
        frame_layout.addWidget(self.progress_bar)
        
        # Metrics display
        self.metrics_frame = QFrame()
        self.metrics_frame.setStyleSheet("""
            QFrame {
                background: rgba(0, 0, 0, 0.3);
                border-radius: 8px;
                padding: 10px;
            }
        """)
        metrics_layout = QHBoxLayout(self.metrics_frame)
        metrics_layout.setSpacing(20)
        
        # Loss display
        loss_container = QVBoxLayout()
        loss_label = QLabel("Loss")
        loss_label.setFont(QFont("Segoe UI", 9))
        loss_label.setStyleSheet("color: #808080; background: transparent;")
        loss_label.setAlignment(Qt.AlignCenter)
        self.loss_value = QLabel("--")
        self.loss_value.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.loss_value.setStyleSheet("color: #FF5722; background: transparent;")
        self.loss_value.setAlignment(Qt.AlignCenter)
        loss_container.addWidget(loss_label)
        loss_container.addWidget(self.loss_value)
        metrics_layout.addLayout(loss_container)
        
        # Accuracy display
        acc_container = QVBoxLayout()
        acc_label = QLabel("Accuracy")
        acc_label.setFont(QFont("Segoe UI", 9))
        acc_label.setStyleSheet("color: #808080; background: transparent;")
        acc_label.setAlignment(Qt.AlignCenter)
        self.acc_value = QLabel("--")
        self.acc_value.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.acc_value.setStyleSheet("color: #4CAF50; background: transparent;")
        self.acc_value.setAlignment(Qt.AlignCenter)
        acc_container.addWidget(acc_label)
        acc_container.addWidget(self.acc_value)
        metrics_layout.addLayout(acc_container)
        
        # ETA display
        eta_container = QVBoxLayout()
        eta_label = QLabel("ETA")
        eta_label.setFont(QFont("Segoe UI", 9))
        eta_label.setStyleSheet("color: #808080; background: transparent;")
        eta_label.setAlignment(Qt.AlignCenter)
        self.eta_value = QLabel("--")
        self.eta_value.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.eta_value.setStyleSheet("color: #2196F3; background: transparent;")
        self.eta_value.setAlignment(Qt.AlignCenter)
        eta_container.addWidget(eta_label)
        eta_container.addWidget(self.eta_value)
        metrics_layout.addLayout(eta_container)
        
        frame_layout.addWidget(self.metrics_frame)
        
        # Cancel button
        self.cancel_btn = QPushButton("Cancel Training")
        self.cancel_btn.setFixedHeight(35)
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background: #f44336;
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #d32f2f;
            }
            QPushButton:pressed {
                background: #b71c1c;
            }
        """)
        self.cancel_btn.clicked.connect(self._on_cancel)
        frame_layout.addWidget(self.cancel_btn)
        
        main_layout.addWidget(self.frame)
        
    def update_progress(self, epoch: int, loss: float = None, accuracy: float = None, eta_seconds: float = None):
        """Update the progress display."""
        self.current_epoch = epoch
        self.progress_bar.setValue(epoch)
        self.status_label.setText(f"Training epoch {epoch} of {self.total_epochs}...")
        
        if loss is not None:
            self.loss_value.setText(f"{loss:.4f}")
        
        if accuracy is not None:
            self.acc_value.setText(f"{accuracy:.1%}")
        
        if eta_seconds is not None:
            if eta_seconds < 60:
                self.eta_value.setText(f"{int(eta_seconds)}s")
            elif eta_seconds < 3600:
                mins = int(eta_seconds // 60)
                secs = int(eta_seconds % 60)
                self.eta_value.setText(f"{mins}m {secs}s")
            else:
                hours = int(eta_seconds // 3600)
                mins = int((eta_seconds % 3600) // 60)
                self.eta_value.setText(f"{hours}h {mins}m")
        
        # Process events to keep UI responsive
        QApplication.processEvents()
        
    def set_completed(self, success: bool = True, message: str = None):
        """Mark training as completed."""
        if success:
            self.status_label.setText(message or "Training completed successfully!")
            self.status_label.setStyleSheet("color: #4CAF50; background: transparent;")
            self.progress_bar.setStyleSheet("""
                QProgressBar {
                    border: none;
                    border-radius: 8px;
                    background: #1a1a1a;
                    text-align: center;
                    color: #ffffff;
                    font-weight: bold;
                }
                QProgressBar::chunk {
                    border-radius: 8px;
                    background: #4CAF50;
                }
            """)
        else:
            self.status_label.setText(message or "Training failed!")
            self.status_label.setStyleSheet("color: #f44336; background: transparent;")
        
        self.cancel_btn.setText("Close")
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background: #424242;
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #616161;
            }
        """)
        self.cancel_btn.clicked.disconnect()
        self.cancel_btn.clicked.connect(self.accept)
        
    def _on_cancel(self):
        """Handle cancel button click."""
        self.is_cancelled = True
        self.status_label.setText("Cancelling training...")
        self.training_cancelled.emit()
        

class DeepLearningModeDialog(QDialog):
    """Dialog asking user to switch to deep learning mode for more layers."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Deep Learning Mode")
        self.setModal(True)
        self.setFixedSize(400, 200)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        
        self._setup_ui()
        
    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        # Dialog frame
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2a2a2a, stop:1 #1e1e1e);
                border-radius: 12px;
                border: 1px solid #3a3a3a;
            }
        """)
        
        # Add shadow
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(0, 0, 0, 150))
        shadow.setOffset(0, 5)
        frame.setGraphicsEffect(shadow)
        
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(20, 20, 20, 20)
        frame_layout.setSpacing(15)
        
        # Title (no emoji)
        title = QLabel("Switch to Deep Learning Mode?")
        title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #ffffff; background: transparent;")
        title.setAlignment(Qt.AlignCenter)
        frame_layout.addWidget(title)
        
        # Message
        message = QLabel(
            "For more than 3 layers, we recommend using Deep Learning Mode "
            "which provides better control over network architecture and training."
        )
        message.setFont(QFont("Segoe UI", 10))
        message.setStyleSheet("color: #a0a0a0; background: transparent;")
        message.setWordWrap(True)
        message.setAlignment(Qt.AlignCenter)
        frame_layout.addWidget(message)
        
        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)
        
        # Ignore button - subtle gray with blue hover
        self.ignore_btn = QPushButton("Ignore")
        self.ignore_btn.setFixedHeight(35)
        self.ignore_btn.setCursor(Qt.PointingHandCursor)
        self.ignore_btn.setStyleSheet("""
            QPushButton {
                background: #3a3a3a;
                color: #a0a0a0;
                border: 1px solid #4a4a4a;
                border-radius: 8px;
                font-weight: bold;
                padding: 0 20px;
            }
            QPushButton:hover {
                background: #4a4a4a;
                color: #ffffff;
                border: 1px solid #2196F3;
            }
        """)
        self.ignore_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.ignore_btn)
        
        # Switch button - blue color matching slider/UI theme
        self.okay_btn = QPushButton("Switch to Deep Learning")
        self.okay_btn.setFixedHeight(35)
        self.okay_btn.setCursor(Qt.PointingHandCursor)
        self.okay_btn.setStyleSheet("""
            QPushButton {
                background: #2196F3;
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                padding: 0 20px;
            }
            QPushButton:hover {
                background: #1976D2;
            }
            QPushButton:pressed {
                background: #1565C0;
            }
        """)
        self.okay_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.okay_btn)
        
        frame_layout.addLayout(btn_layout)
        
        main_layout.addWidget(frame)

