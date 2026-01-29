"""Sound Manager for UI sound effects.

Uses a fresh QSoundEffect instance for each play to ensure sounds always work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, List

from PySide6.QtCore import QUrl, QObject, Slot, QTimer
from PySide6.QtMultimedia import QSoundEffect


class SoundManager(QObject):
    """Manages sound effects for the application.
    
    Creates fresh QSoundEffect instances for each play call to ensure
    sounds always play regardless of application state, zoom level,
    or rapid repeated triggering.
    """
    
    _instance: Optional["SoundManager"] = None
    MAX_ACTIVE_SOUNDS = 8  # Maximum concurrent sounds before cleanup
    
    def __init__(self, parent: Optional[QObject] = None):
        """Initialize sound manager."""
        super().__init__(parent)
        self._enabled = True
        self._sounds_dir = Path(__file__).parent / "sounds"
        self._active_sounds: List[QSoundEffect] = []  # Track active sounds for cleanup
        
        # Verify sound files exist at startup
        self._connect_path = self._sounds_dir / "connect.wav"
        self._disconnect_path = self._sounds_dir / "disconnect.wav"
        
        # Setup cleanup timer - cleans up finished sounds every 500ms
        self._cleanup_timer = QTimer(self)
        self._cleanup_timer.timeout.connect(self._cleanup_finished_sounds)
        self._cleanup_timer.start(500)
    
    @classmethod
    def instance(cls) -> "SoundManager":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = SoundManager()
        return cls._instance
    
    def _cleanup_finished_sounds(self) -> None:
        """Remove finished sound instances to prevent memory buildup."""
        # Keep only sounds that are still playing
        still_playing = []
        for sound in self._active_sounds:
            if sound.isPlaying():
                still_playing.append(sound)
            else:
                # Schedule for deletion
                sound.deleteLater()
        self._active_sounds = still_playing
    
    def _force_cleanup_oldest(self) -> None:
        """Force cleanup oldest sounds if we have too many active."""
        while len(self._active_sounds) >= self.MAX_ACTIVE_SOUNDS:
            oldest = self._active_sounds.pop(0)
            oldest.stop()
            oldest.deleteLater()
    
    def _play_sound(self, file_path: Path) -> None:
        """Play a sound by creating a fresh QSoundEffect instance."""
        if not self._enabled:
            return
        
        if not file_path.exists():
            return
        
        # Force cleanup if too many active sounds
        self._force_cleanup_oldest()
        
        # Create fresh sound effect instance
        sound = QSoundEffect(self)
        sound.setSource(QUrl.fromLocalFile(str(file_path)))
        sound.setVolume(1.0)
        
        # Track this sound for cleanup
        self._active_sounds.append(sound)
        
        # Play immediately
        sound.play()

    @Slot()
    def play_connect(self) -> None:
        """Play the connection sound effect."""
        self._play_sound(self._connect_path)
    
    @Slot()
    def play_disconnect(self) -> None:
        """Play the disconnection sound effect."""
        self._play_sound(self._disconnect_path)
    
    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable sound effects."""
        self._enabled = enabled
    
    def is_enabled(self) -> bool:
        """Check if sound effects are enabled."""
        return self._enabled
    
    def reload_sounds(self) -> None:
        """Force reload all sound effects (stop all active sounds)."""
        for sound in self._active_sounds:
            sound.stop()
            sound.deleteLater()
        self._active_sounds.clear()
