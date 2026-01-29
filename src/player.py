"""
Video Player using PyQt6

A video player window that can be shown/hidden and
maintains playback position when paused.
"""

from pathlib import Path

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtWidgets import QMainWindow, QWidget, QVBoxLayout


class VideoPlayer(QMainWindow):
    """Video player window that appears when attention is lost."""

    # Signals
    playback_finished = pyqtSignal()
    playback_started = pyqtSignal()
    playback_paused = pyqtSignal()

    def __init__(self, parent=None):
        """Initialize the video player."""
        super().__init__(parent)

        self.setWindowTitle("Atenção!")
        self.setMinimumSize(640, 480)
        self.resize(800, 600)

        # Keep window on top but with normal window frame
        self.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint)

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(0, 0, 0, 0)

        # Video widget
        self._video_widget = QVideoWidget()
        self._video_widget.setStyleSheet("background-color: black;")
        layout.addWidget(self._video_widget)

        # Audio output
        self._audio_output = QAudioOutput()
        self._audio_output.setVolume(1.0)

        # Media player
        self._player = QMediaPlayer()
        self._player.setVideoOutput(self._video_widget)
        self._player.setAudioOutput(self._audio_output)

        # Connect signals
        self._player.mediaStatusChanged.connect(self._on_media_status_changed)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._player.errorOccurred.connect(self._on_error)

        # State
        self._video_path: str | None = None
        self._is_playing = False

    def set_video(self, video_path: str) -> bool:
        """
        Set the video file to play.

        Args:
            video_path: Path to the MP4 file

        Returns:
            True if the video was set successfully
        """
        path = Path(video_path)

        if not path.exists():
            print(f"Video file not found: {video_path}")
            return False

        if not path.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
            print(f"Unsupported video format: {path.suffix}")
            return False

        self._video_path = video_path
        self._player.setSource(QUrl.fromLocalFile(str(path.absolute())))

        return True

    def play(self):
        """Start video playback from the beginning."""
        if self._video_path is None:
            print("Nenhum vídeo definido")
            return

        # Always start from beginning
        self._player.setPosition(0)
        
        # Show window and start playing
        self._show_window()
        self._player.play()
        self._is_playing = True
        self.playback_started.emit()

    def pause(self):
        """Pause video playback (maintains position)."""
        self._player.pause()
        self._is_playing = False
        self.hide()
        self.playback_paused.emit()

    def stop(self):
        """Stop video playback and reset to beginning."""
        self._player.stop()
        self._is_playing = False
        self.hide()

    def toggle(self):
        """Toggle between play and pause."""
        if self._is_playing:
            self.pause()
        else:
            self.play()

    def is_playing(self) -> bool:
        """Check if video is currently playing."""
        return self._is_playing

    def set_volume(self, volume: float):
        """
        Set playback volume.

        Args:
            volume: Volume level from 0.0 to 1.0
        """
        self._audio_output.setVolume(max(0.0, min(1.0, volume)))

    def get_position(self) -> int:
        """Get current playback position in milliseconds."""
        return self._player.position()

    def get_duration(self) -> int:
        """Get video duration in milliseconds."""
        return self._player.duration()

    def _show_window(self):
        """Show the player window centered on screen."""
        # Center the window on screen
        screen = self.screen()
        if screen:
            screen_geometry = screen.geometry()
            x = (screen_geometry.width() - self.width()) // 2
            y = (screen_geometry.height() - self.height()) // 2
            self.move(x, y)

        self.show()
        self.raise_()
        self.activateWindow()

    def _on_media_status_changed(self, status):
        """Handle media status changes."""
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            # Video finished - reset to beginning
            self._player.setPosition(0)
            self._is_playing = False
            self.hide()
            self.playback_finished.emit()

    def _on_playback_state_changed(self, state):
        """Handle playback state changes."""
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self._is_playing = True
        elif state == QMediaPlayer.PlaybackState.PausedState:
            self._is_playing = False
        elif state == QMediaPlayer.PlaybackState.StoppedState:
            self._is_playing = False

    def _on_error(self, error, error_string):
        """Handle player errors."""
        print(f"Video player error: {error_string}")

    def keyPressEvent(self, event):
        """Handle key press events."""
        # Allow escape to close the player
        if event.key() == Qt.Key.Key_Escape:
            self.pause()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        """Handle window close event."""
        self.pause()
        event.accept()
