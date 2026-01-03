"""Sound Manager for UI sound effects."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QUrl, QObject, Slot
from PySide6.QtMultimedia import QSoundEffect


class SoundManager(QObject):
    """Manages sound effects for the application."""
    
    _instance: Optional["SoundManager"] = None
    
    def __init__(self, parent: Optional[QObject] = None):
        """Initialize sound manager."""
        super().__init__(parent)
        self._connect_sound: Optional[QSoundEffect] = None
        self._disconnect_sound: Optional[QSoundEffect] = None
        self._enabled = True
        self._load_sounds()
    
    @classmethod
    def instance(cls) -> "SoundManager":
        """Get singleton instance."""
        if cls._instance is None:
            # Create without parent, or could use QCoreApplication.instance() if available
            # For now, keeping it unparented is standard for singletons, but since it's a QObject,
            # we need to be careful not to let it be garbage collected if not stored.
            # Storing in _instance keeps it alive.
            cls._instance = SoundManager()
        return cls._instance
    
    def _load_sounds(self) -> None:
        """Load sound effects from files."""
        sounds_dir = Path(__file__).parent / "sounds"
        
        # Load connect sound
        connect_path = sounds_dir / "connect.wav"
        if connect_path.exists():
            # Pass 'self' as parent to keep sound effect alive with the manager
            self._connect_sound = QSoundEffect(self)
            self._connect_sound.setSource(QUrl.fromLocalFile(str(connect_path)))
            self._connect_sound.setVolume(1.0)  # 100% volume
        
        # Load disconnect sound
        disconnect_path = sounds_dir / "disconnect.wav"
        if disconnect_path.exists():
            # Pass 'self' as parent
            self._disconnect_sound = QSoundEffect(self)
            self._disconnect_sound.setSource(QUrl.fromLocalFile(str(disconnect_path)))
            self._disconnect_sound.setVolume(1.0)  # 100% volume
    
    def _check_and_play(self, sound: QSoundEffect) -> None:
        """Helper to safely play sound with error recovery."""
        if not self._enabled or not sound:
            return
            
        # If in error state, try to re-source (simple recovery)
        if sound.status() == QSoundEffect.Status.Error:
            source = sound.source()
            sound.setSource(QUrl())  # Clear
            sound.setSource(source)  # Reload
            
        if sound.isPlaying():
            sound.stop()
            
        sound.play()

    @Slot()
    def play_connect(self) -> None:
        """Play the connection sound effect."""
        self._check_and_play(self._connect_sound)
    
    @Slot()
    def play_disconnect(self) -> None:
        """Play the disconnection sound effect."""
        self._check_and_play(self._disconnect_sound)
    
    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable sound effects."""
        self._enabled = enabled
    
    def is_enabled(self) -> bool:
        """Check if sound effects are enabled."""
        return self._enabled

