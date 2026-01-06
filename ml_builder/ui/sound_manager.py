"""Sound Manager for UI sound effects."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, List

from PySide6.QtCore import QUrl, QObject, Slot, QTimer
from PySide6.QtMultimedia import QSoundEffect


class SoundManager(QObject):
    """Manages sound effects for the application.
    
    Uses a pool of QSoundEffect instances per sound type to ensure
    sounds always play even with rapid repeated use.
    """
    
    _instance: Optional["SoundManager"] = None
    POOL_SIZE = 4  # Number of instances per sound type
    
    def __init__(self, parent: Optional[QObject] = None):
        """Initialize sound manager."""
        super().__init__(parent)
        self._connect_sounds: List[QSoundEffect] = []
        self._disconnect_sounds: List[QSoundEffect] = []
        self._connect_index = 0
        self._disconnect_index = 0
        self._enabled = True
        self._sounds_dir = Path(__file__).parent / "sounds"
        self._load_sounds()
    
    @classmethod
    def instance(cls) -> "SoundManager":
        """Get singleton instance."""
        if cls._instance is None:
            cls._instance = SoundManager()
        return cls._instance
    
    def _create_sound_effect(self, file_path: Path) -> Optional[QSoundEffect]:
        """Create a single QSoundEffect instance."""
        if not file_path.exists():
            return None
        
        sound = QSoundEffect(self)
        sound.setSource(QUrl.fromLocalFile(str(file_path)))
        sound.setVolume(1.0)
        return sound
    
    def _load_sounds(self) -> None:
        """Load sound effect pools from files."""
        connect_path = self._sounds_dir / "connect.wav"
        disconnect_path = self._sounds_dir / "disconnect.wav"
        
        # Create pool of connect sounds
        self._connect_sounds = []
        for _ in range(self.POOL_SIZE):
            sound = self._create_sound_effect(connect_path)
            if sound:
                self._connect_sounds.append(sound)
        
        # Create pool of disconnect sounds
        self._disconnect_sounds = []
        for _ in range(self.POOL_SIZE):
            sound = self._create_sound_effect(disconnect_path)
            if sound:
                self._disconnect_sounds.append(sound)
    
    def _play_from_pool(self, pool: List[QSoundEffect], index_attr: str) -> None:
        """Play a sound from a pool, cycling through instances."""
        if not self._enabled or not pool:
            return
        
        # Get current index and increment for next time
        current_index = getattr(self, index_attr)
        setattr(self, index_attr, (current_index + 1) % len(pool))
        
        sound = pool[current_index]
        
        # Check sound status and try to recover if needed
        status = sound.status()
        
        if status == QSoundEffect.Status.Error:
            # Reload the sound source
            source = sound.source()
            sound.setSource(QUrl())
            sound.setSource(source)
        elif status == QSoundEffect.Status.Null:
            # Sound was never loaded or lost - reload
            if index_attr == "_connect_index":
                sound.setSource(QUrl.fromLocalFile(str(self._sounds_dir / "connect.wav")))
            else:
                sound.setSource(QUrl.fromLocalFile(str(self._sounds_dir / "disconnect.wav")))
            sound.setVolume(1.0)
        
        # Stop if still playing (allows rapid re-trigger)
        if sound.isPlaying():
            sound.stop()
        
        # Play the sound
        sound.play()

    @Slot()
    def play_connect(self) -> None:
        """Play the connection sound effect."""
        self._play_from_pool(self._connect_sounds, "_connect_index")
    
    @Slot()
    def play_disconnect(self) -> None:
        """Play the disconnection sound effect."""
        self._play_from_pool(self._disconnect_sounds, "_disconnect_index")
    
    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable sound effects."""
        self._enabled = enabled
    
    def is_enabled(self) -> bool:
        """Check if sound effects are enabled."""
        return self._enabled
    
    def reload_sounds(self) -> None:
        """Force reload all sound effects (call this if sounds stop working)."""
        # Clear existing sounds
        for sound in self._connect_sounds:
            sound.stop()
        for sound in self._disconnect_sounds:
            sound.stop()
        
        self._connect_sounds.clear()
        self._disconnect_sounds.clear()
        self._connect_index = 0
        self._disconnect_index = 0
        
        # Reload all sounds
        self._load_sounds()
