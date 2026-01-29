"""
Main Application Window

The primary interface with camera preview, status indicators,
and controls for the attention monitoring system.
"""

import cv2
import numpy as np
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QGroupBox,
    QSlider, QCheckBox, QFrame, QMessageBox, QComboBox
)

from src.camera import CameraWorker
from src.player import VideoPlayer


class MainWindow(QMainWindow):
    """Main application window with camera preview and controls."""

    def __init__(self):
        """Initialize the main window."""
        super().__init__()

        self.setWindowTitle("Monitor de Atenção")
        self.setMinimumSize(800, 600)

        # State
        self._monitoring = False
        self._video_path: str | None = None
        self._camera_ready = False
        self._attention_restored_time = None  # For debounce

        # Debounce timer for pausing video
        self._pause_debounce_timer = QTimer()
        self._pause_debounce_timer.setSingleShot(True)
        self._pause_debounce_timer.timeout.connect(self._debounced_pause_video)

        # Create components
        self._camera_worker = CameraWorker()
        self._video_player = VideoPlayer()

        # Setup UI
        self._setup_ui()
        self._connect_signals()

        # Start camera immediately
        QTimer.singleShot(100, self._start_camera)

    def _setup_ui(self):
        """Setup the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # Left side - Camera preview
        preview_group = self._create_preview_group()
        main_layout.addWidget(preview_group, stretch=2)

        # Right side - Controls
        controls_group = self._create_controls_group()
        main_layout.addWidget(controls_group, stretch=1)

        # Status bar
        self.statusBar().showMessage("Iniciando câmera...")

    def _create_preview_group(self) -> QGroupBox:
        """Create the camera preview group."""
        group = QGroupBox("Preview da Câmera")
        layout = QVBoxLayout(group)

        # Preview label
        self._preview_label = QLabel()
        self._preview_label.setMinimumSize(480, 360)
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_label.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                border: 2px solid #333;
                border-radius: 8px;
            }
        """)
        self._preview_label.setText("Aguardando câmera...")
        layout.addWidget(self._preview_label)

        # Status indicators
        status_frame = QFrame()
        status_frame.setStyleSheet("""
            QFrame {
                background-color: #2a2a2a;
                border-radius: 8px;
                padding: 10px;
            }
        """)
        status_layout = QHBoxLayout(status_frame)

        self._face_indicator = self._create_status_indicator("Rosto")
        status_layout.addWidget(self._face_indicator)

        self._gaze_indicator = self._create_status_indicator("Olhando")
        status_layout.addWidget(self._gaze_indicator)

        self._phone_indicator = self._create_status_indicator("Celular")
        status_layout.addWidget(self._phone_indicator)

        layout.addWidget(status_frame)

        return group

    def _create_status_indicator(self, label: str) -> QWidget:
        """Create a status indicator widget."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        led = QLabel()
        led.setFixedSize(20, 20)
        led.setStyleSheet("""
            QLabel {
                background-color: #555;
                border-radius: 10px;
                border: 2px solid #333;
            }
        """)
        layout.addWidget(led, alignment=Qt.AlignmentFlag.AlignCenter)

        text = QLabel(label)
        text.setStyleSheet("color: #aaa; font-size: 12px;")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(text)

        widget.led = led
        return widget

    def _create_controls_group(self) -> QGroupBox:
        """Create the controls group."""
        group = QGroupBox("Controles")
        layout = QVBoxLayout(group)
        layout.setSpacing(15)

        # Camera selection
        camera_group = QGroupBox("Câmera")
        camera_layout = QVBoxLayout(camera_group)
        
        self._camera_combo = QComboBox()
        self._populate_cameras()
        self._camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        camera_layout.addWidget(self._camera_combo)
        
        layout.addWidget(camera_group)

        # Video selection
        video_group = QGroupBox("Arquivo de Vídeo")
        video_layout = QVBoxLayout(video_group)

        self._video_label = QLabel("Nenhum vídeo selecionado")
        self._video_label.setWordWrap(True)
        self._video_label.setStyleSheet("color: #888;")
        video_layout.addWidget(self._video_label)

        select_btn = QPushButton("Selecionar Vídeo (MP4)")
        select_btn.clicked.connect(self._select_video)
        video_layout.addWidget(select_btn)

        layout.addWidget(video_group)

        # Detection options
        detection_group = QGroupBox("Opções de Detecção")
        detection_layout = QVBoxLayout(detection_group)

        self._gaze_checkbox = QCheckBox("Detectar direção do olhar")
        self._gaze_checkbox.setChecked(True)
        self._gaze_checkbox.stateChanged.connect(self._on_gaze_option_changed)
        detection_layout.addWidget(self._gaze_checkbox)

        self._phone_checkbox = QCheckBox("Detectar uso de celular")
        self._phone_checkbox.setChecked(True)
        self._phone_checkbox.stateChanged.connect(self._on_phone_option_changed)
        detection_layout.addWidget(self._phone_checkbox)

        layout.addWidget(detection_group)

        # Sensitivity settings
        sensitivity_group = QGroupBox("Sensibilidade")
        sensitivity_layout = QVBoxLayout(sensitivity_group)

        gaze_label = QLabel("Tolerância do olhar:")
        sensitivity_layout.addWidget(gaze_label)

        self._gaze_slider = QSlider(Qt.Orientation.Horizontal)
        self._gaze_slider.setRange(10, 50)
        self._gaze_slider.setValue(35)
        self._gaze_slider.valueChanged.connect(self._on_gaze_sensitivity_changed)
        sensitivity_layout.addWidget(self._gaze_slider)

        phone_label = QLabel("Confiança na detecção de celular:")
        sensitivity_layout.addWidget(phone_label)

        self._phone_slider = QSlider(Qt.Orientation.Horizontal)
        self._phone_slider.setRange(30, 90)
        self._phone_slider.setValue(50)
        self._phone_slider.valueChanged.connect(self._on_phone_sensitivity_changed)
        sensitivity_layout.addWidget(self._phone_slider)

        layout.addWidget(sensitivity_group)

        # Control buttons
        buttons_layout = QVBoxLayout()

        self._start_btn = QPushButton("Iniciar Monitoramento")
        self._start_btn.setMinimumHeight(50)
        self._start_btn.setFont(QFont("", 14, QFont.Weight.Bold))
        self._start_btn.setEnabled(False)  # Disabled until video is selected
        self._start_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7d46;
                color: white;
                border-radius: 8px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #3a9d5a;
            }
            QPushButton:pressed {
                background-color: #236038;
            }
            QPushButton:disabled {
                background-color: #555;
                color: #888;
            }
        """)
        self._start_btn.clicked.connect(self._toggle_monitoring)
        buttons_layout.addWidget(self._start_btn)

        self._test_video_btn = QPushButton("Testar Vídeo")
        self._test_video_btn.clicked.connect(self._test_video)
        self._test_video_btn.setEnabled(False)
        buttons_layout.addWidget(self._test_video_btn)

        layout.addLayout(buttons_layout)
        layout.addStretch()

        return group

    def _connect_signals(self):
        """Connect signals and slots."""
        self._camera_worker.frame_ready.connect(self._update_preview)
        self._camera_worker.attention_changed.connect(self._on_attention_changed)
        self._camera_worker.error_occurred.connect(self._on_camera_error)
        self._camera_worker.camera_ready.connect(self._on_camera_ready)
        self._video_player.playback_finished.connect(self._on_video_finished)

    def _start_camera(self):
        """Start the camera (called on app startup)."""
        print("[App] Solicitando permissão de câmera...", flush=True)
        self.statusBar().showMessage("Solicitando permissão de câmera...")
        
        # Request camera permission from main thread (required on macOS)
        import cv2
        
        # Store cap as instance variable to keep it open during permission request
        self._temp_cap = cv2.VideoCapture(0)
        
        # Use timer to check if camera opened (allows main loop to process permission dialog)
        self._permission_check_count = 0
        self._permission_timer = QTimer()
        self._permission_timer.timeout.connect(self._check_camera_permission)
        self._permission_timer.start(500)  # Check every 500ms
    
    def _check_camera_permission(self):
        """Check if camera permission was granted."""
        self._permission_check_count += 1
        
        if hasattr(self, '_temp_cap') and self._temp_cap.isOpened():
            print("[App] Permissão de câmera concedida!", flush=True)
            self._permission_timer.stop()
            self._temp_cap.release()
            del self._temp_cap
            
            # Start the camera worker
            print("[App] Iniciando thread da câmera...", flush=True)
            self._camera_worker.start()
            
        elif self._permission_check_count >= 20:  # 10 seconds timeout
            print("[App] Timeout aguardando permissão de câmera", flush=True)
            self._permission_timer.stop()
            if hasattr(self, '_temp_cap'):
                self._temp_cap.release()
                del self._temp_cap
            
            self._preview_label.setText(
                "Não foi possível acessar a câmera.\n\n"
                "Por favor, conceda permissão em:\n"
                "Preferências do Sistema > Privacidade > Câmera\n\n"
                "Depois reinicie o aplicativo."
            )
            self.statusBar().showMessage("Erro: Permissão de câmera necessária")

    def _on_camera_ready(self):
        """Called when camera is successfully opened."""
        print("[App] Câmera pronta!", flush=True)
        self._camera_ready = True
        self.statusBar().showMessage("Câmera pronta - Selecione um vídeo para iniciar o monitoramento")

    def _update_preview(self, frame):
        """Update the camera preview with a new frame."""
        if frame is None:
            return

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)

            scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
                self._preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self._preview_label.setPixmap(scaled_pixmap)
        except Exception as e:
            print(f"[App] Erro ao atualizar preview: {e}", flush=True)

    def _on_attention_changed(self, face_detected: bool, looking: bool, phone_detected: bool):
        """Handle attention state changes."""
        self._update_indicator(self._face_indicator.led, face_detected, "#4CAF50", "#555")
        self._update_indicator(self._gaze_indicator.led, looking, "#4CAF50", "#f44336")
        self._update_indicator(self._phone_indicator.led, phone_detected, "#f44336", "#555")

        if face_detected:
            attention_lost = not looking or phone_detected

            if attention_lost:
                # Cancel any pending pause
                self._pause_debounce_timer.stop()
                
                if not self._video_player.is_playing():
                    self._video_player.play()
                    self.statusBar().showMessage("Atenção perdida - Reproduzindo vídeo")
            else:
                # Attention restored - start debounce timer (1 second)
                if self._video_player.is_playing() and not self._pause_debounce_timer.isActive():
                    self.statusBar().showMessage("Atenção detectada - Pausando em 1s...")
                    self._pause_debounce_timer.start(1000)  # 1 second debounce

    def _debounced_pause_video(self):
        """Pause video after debounce period."""
        if self._video_player.is_playing():
            self._video_player.pause()
            self.statusBar().showMessage("Atenção restaurada - Vídeo pausado")

    def _update_indicator(self, led: QLabel, active: bool, active_color: str, inactive_color: str):
        """Update an indicator LED color."""
        color = active_color if active else inactive_color
        led.setStyleSheet(f"""
            QLabel {{
                background-color: {color};
                border-radius: 10px;
                border: 2px solid #333;
            }}
        """)

    def _populate_cameras(self):
        """Populate the camera dropdown with available cameras."""
        import cv2
        
        self._camera_combo.clear()
        self._available_cameras = []
        
        # Test cameras 0-5
        for i in range(6):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                # Try to get camera name (may not work on all systems)
                ret, _ = cap.read()
                if ret:
                    self._available_cameras.append(i)
                    self._camera_combo.addItem(f"Câmera {i}", i)
                cap.release()
        
        if not self._available_cameras:
            self._camera_combo.addItem("Nenhuma câmera encontrada", -1)
        else:
            # Default to camera 0 if available, otherwise first available
            default_idx = 0 if 0 in self._available_cameras else self._available_cameras[0]
            combo_idx = self._available_cameras.index(default_idx)
            self._camera_combo.setCurrentIndex(combo_idx)

    def _on_camera_changed(self, index):
        """Handle camera selection change."""
        if index < 0 or not self._available_cameras:
            return
            
        camera_index = self._camera_combo.currentData()
        if camera_index is not None and camera_index >= 0:
            print(f"[App] Câmera selecionada: {camera_index}", flush=True)
            
            # Restart camera with new index
            if self._camera_worker.isRunning():
                self._camera_worker.stop()
            
            self._camera_worker = CameraWorker(camera_index=camera_index)
            self._camera_worker.frame_ready.connect(self._update_preview)
            self._camera_worker.attention_changed.connect(self._on_attention_changed)
            self._camera_worker.error_occurred.connect(self._on_camera_error)
            self._camera_worker.camera_ready.connect(self._on_camera_ready)
            
            self._camera_ready = False
            self._start_camera()

    def _select_video(self):
        """Open file dialog to select video."""
        # Default to project's videos folder
        videos_folder = Path(__file__).parent.parent / "videos"
        if not videos_folder.exists():
            videos_folder = Path.home()
            
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar Arquivo de Vídeo",
            str(videos_folder),
            "Arquivos de Vídeo (*.mp4 *.avi *.mov *.mkv *.webm);;Todos os Arquivos (*)"
        )

        if file_path:
            self._video_path = file_path
            self._video_label.setText(Path(file_path).name)
            self._video_label.setStyleSheet("color: #4CAF50;")
            self._video_player.set_video(file_path)
            self._test_video_btn.setEnabled(True)
            self._start_btn.setEnabled(self._camera_ready)
            self.statusBar().showMessage(f"Vídeo carregado: {Path(file_path).name}")

    def _toggle_monitoring(self):
        """Start or stop monitoring."""
        if self._monitoring:
            self._stop_monitoring()
        else:
            self._start_monitoring()

    def _start_monitoring(self):
        """Start the monitoring process."""
        if not self._video_path:
            self.statusBar().showMessage("Por favor, selecione um vídeo primeiro")
            return

        if not self._camera_ready:
            self.statusBar().showMessage("Aguardando câmera...")
            return

        self._monitoring = True
        self._camera_worker.set_monitoring_enabled(True)
        
        self._start_btn.setText("Parar Monitoramento")
        self._start_btn.setStyleSheet("""
            QPushButton {
                background-color: #c62828;
                color: white;
                border-radius: 8px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #e53935;
            }
            QPushButton:pressed {
                background-color: #b71c1c;
            }
        """)
        self.statusBar().showMessage("Monitoramento ativo - Detectando atenção...")

    def _stop_monitoring(self):
        """Stop the monitoring process."""
        self._monitoring = False
        self._camera_worker.set_monitoring_enabled(False)
        
        self._start_btn.setText("Iniciar Monitoramento")
        self._start_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7d46;
                color: white;
                border-radius: 8px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #3a9d5a;
            }
            QPushButton:pressed {
                background-color: #236038;
            }
            QPushButton:disabled {
                background-color: #555;
                color: #888;
            }
        """)

        if self._video_player.is_playing():
            self._video_player.stop()

        # Reset indicators
        self._update_indicator(self._face_indicator.led, False, "#4CAF50", "#555")
        self._update_indicator(self._gaze_indicator.led, False, "#4CAF50", "#555")
        self._update_indicator(self._phone_indicator.led, False, "#f44336", "#555")

        self.statusBar().showMessage("Monitoramento parado")

    def _test_video(self):
        """Test video playback."""
        if self._video_path:
            self._video_player.play()

    def _on_video_finished(self):
        """Handle video playback finished."""
        self.statusBar().showMessage("Vídeo finalizado")

    def _on_camera_error(self, error: str):
        """Handle camera errors."""
        print(f"[App] Erro na câmera: {error}", flush=True)
        self.statusBar().showMessage("Erro na câmera")
        self._preview_label.setText(f"Erro:\n{error}")
        
        # Show error dialog
        QMessageBox.critical(
            self,
            "Erro na Câmera",
            error,
            QMessageBox.StandardButton.Ok
        )

    def _on_gaze_option_changed(self, state):
        """Handle gaze detection option change."""
        self._camera_worker.set_gaze_enabled(state == Qt.CheckState.Checked.value)

    def _on_phone_option_changed(self, state):
        """Handle phone detection option change."""
        self._camera_worker.set_phone_enabled(state == Qt.CheckState.Checked.value)

    def _on_gaze_sensitivity_changed(self, value):
        """Handle gaze sensitivity slider change."""
        threshold = value / 100.0
        self._camera_worker.set_gaze_sensitivity(threshold, threshold + 0.05)

    def _on_phone_sensitivity_changed(self, value):
        """Handle phone confidence slider change."""
        confidence = value / 100.0
        self._camera_worker.set_phone_confidence(confidence)

    def closeEvent(self, event):
        """Handle window close event."""
        print("[App] Fechando aplicação...", flush=True)
        self._camera_worker.stop()
        self._video_player.close()
        event.accept()
