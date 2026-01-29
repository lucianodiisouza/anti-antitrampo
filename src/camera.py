"""
Camera Worker Thread

Handles webcam capture and processes frames through
gaze and phone detectors in a separate thread.
"""

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, QMutex


class CameraWorker(QThread):
    """Worker thread for camera capture and frame processing."""

    # Signals - use 'object' type for numpy arrays to avoid PyQt issues
    frame_ready = pyqtSignal(object)  # Emits processed frame for preview
    attention_changed = pyqtSignal(bool, bool, bool)  # (face_detected, looking, phone_detected)
    error_occurred = pyqtSignal(str)  # Emits error messages
    camera_ready = pyqtSignal()  # Emitted when camera is successfully opened

    def __init__(self, camera_index: int = 0, target_fps: int = 15):
        """Initialize the camera worker."""
        super().__init__()

        self.camera_index = camera_index
        self.target_fps = target_fps
        self.frame_delay = int(1000 / target_fps)

        self._running = False
        self._mutex = QMutex()

        # Detectors
        self._gaze_detector = None
        self._phone_detector = None
        self._detectors_initialized = False

        # Mode settings
        self.monitoring_enabled = False  # When False, just show preview without detection
        self.gaze_enabled = True
        self.phone_enabled = True

        # Sensitivity settings
        self.gaze_h_threshold = 0.35
        self.gaze_v_threshold = 0.4
        self.phone_confidence = 0.5

    def set_monitoring_enabled(self, enabled: bool):
        """Enable/disable monitoring (detection)."""
        self._mutex.lock()
        self.monitoring_enabled = enabled
        self._mutex.unlock()

    def set_gaze_sensitivity(self, horizontal: float, vertical: float):
        """Update gaze detection sensitivity."""
        self._mutex.lock()
        self.gaze_h_threshold = horizontal
        self.gaze_v_threshold = vertical
        if self._gaze_detector:
            self._gaze_detector.horizontal_threshold = horizontal
            self._gaze_detector.vertical_threshold = vertical
        self._mutex.unlock()

    def set_phone_confidence(self, confidence: float):
        """Update phone detection confidence threshold."""
        self._mutex.lock()
        self.phone_confidence = confidence
        if self._phone_detector:
            self._phone_detector.confidence_threshold = confidence
        self._mutex.unlock()

    def _init_detectors(self):
        """Initialize the detectors (lazy loading)."""
        if self._detectors_initialized:
            return True
            
        from src.detectors import GazeDetector, PhoneDetector

        print("[Camera] Inicializando detectores...", flush=True)
        try:
            self._gaze_detector = GazeDetector(
                horizontal_threshold=self.gaze_h_threshold,
                vertical_threshold=self.gaze_v_threshold
            )
            print("[Camera] Detector de olhar inicializado", flush=True)
        except Exception as e:
            print(f"[Camera] Erro no detector de olhar: {e}", flush=True)
            self.error_occurred.emit(f"Erro no detector de olhar: {e}")
            return False

        try:
            self._phone_detector = PhoneDetector(
                confidence_threshold=self.phone_confidence
            )
            print("[Camera] Detector de celular inicializado", flush=True)
        except Exception as e:
            print(f"[Camera] Erro no detector de celular: {e}", flush=True)
            self.error_occurred.emit(f"Erro no detector de celular: {e}")
            return False

        self._detectors_initialized = True
        return True

    def run(self):
        """Main thread loop - captures and processes frames."""
        print("[Camera] Iniciando thread da câmera...", flush=True)

        # Open camera
        print(f"[Camera] Abrindo câmera {self.camera_index}...", flush=True)
        
        # Try different backends
        cap = None
        backends = [
            (cv2.CAP_AVFOUNDATION, "AVFoundation"),
            (cv2.CAP_ANY, "Default"),
        ]
        
        for backend_id, backend_name in backends:
            print(f"[Camera] Tentando backend {backend_name}...", flush=True)
            cap = cv2.VideoCapture(self.camera_index, backend_id)
            if cap.isOpened():
                print(f"[Camera] Backend {backend_name} funcionou!", flush=True)
                break
            cap.release()
            cap = None

        if cap is None or not cap.isOpened():
            error_msg = (
                f"Não foi possível abrir a câmera.\n\n"
                f"Verifique se:\n"
                f"1. A câmera está conectada\n"
                f"2. Nenhum outro app está usando a câmera\n"
                f"3. O Terminal/Python tem permissão de câmera em:\n"
                f"   Preferências do Sistema > Privacidade > Câmera"
            )
            print(f"[Camera] ERRO: {error_msg}", flush=True)
            self.error_occurred.emit(error_msg)
            return

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        print("[Camera] Câmera aberta com sucesso!", flush=True)
        self.camera_ready.emit()

        self._running = True
        last_attention_state = (False, True, False)
        frame_count = 0

        while self._running:
            ret, frame = cap.read()

            if not ret:
                print("[Camera] Falha ao ler frame", flush=True)
                continue  # Try again instead of breaking

            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Check if monitoring is enabled
            self._mutex.lock()
            monitoring = self.monitoring_enabled
            gaze_enabled = self.gaze_enabled
            phone_enabled = self.phone_enabled
            self._mutex.unlock()

            face_detected = False
            looking_at_screen = True
            phone_detected = False

            if monitoring:
                # Initialize detectors if needed
                if not self._detectors_initialized:
                    if not self._init_detectors():
                        self.monitoring_enabled = False
                        monitoring = False

                if monitoring:
                    # Gaze detection
                    if gaze_enabled and self._gaze_detector:
                        looking_at_screen, gaze_info = self._gaze_detector.detect(frame)
                        face_detected = gaze_info["face_detected"]
                        if face_detected:
                            self._draw_gaze_debug(frame, gaze_info, looking_at_screen)

                    # Phone detection
                    if phone_enabled and self._phone_detector:
                        phone_detected, phone_info = self._phone_detector.detect(frame)
                        if phone_detected and phone_info["bbox"]:
                            self._draw_phone_debug(frame, phone_info)

                    # Check if attention state changed
                    current_state = (face_detected, looking_at_screen, phone_detected)
                    if current_state != last_attention_state:
                        self.attention_changed.emit(face_detected, looking_at_screen, phone_detected)
                        last_attention_state = current_state

            # Always emit frame for preview
            self.frame_ready.emit(frame.copy())

            frame_count += 1
            if frame_count % 100 == 0:
                print(f"[Camera] Frames processados: {frame_count}", flush=True)

            # Control frame rate
            cv2.waitKey(self.frame_delay)

        # Cleanup
        print("[Camera] Encerrando câmera...", flush=True)
        cap.release()

        if self._gaze_detector:
            self._gaze_detector.close()
        if self._phone_detector:
            self._phone_detector.close()

    def _draw_gaze_debug(self, frame, gaze_info: dict, looking: bool):
        """Draw gaze detection debug information on frame."""
        color = (0, 255, 0) if looking else (0, 0, 255)
        status = "OLHANDO" if looking else "NAO OLHANDO"
        cv2.putText(frame, f"Olhar: {status}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        left_h, left_v = gaze_info["left_gaze"]
        right_h, right_v = gaze_info["right_gaze"]
        cv2.putText(frame, f"E: ({left_h:.2f}, {left_v:.2f})", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"D: ({right_h:.2f}, {right_v:.2f})", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def _draw_phone_debug(self, frame, phone_info: dict):
        """Draw phone detection bounding box on frame."""
        bbox = phone_info["bbox"]
        confidence = phone_info["confidence"]
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 165, 255), 2)
        cv2.putText(frame, f"Celular: {confidence:.2f}", (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    def stop(self):
        """Stop the camera capture loop."""
        self._running = False
        self.wait()

    def set_gaze_enabled(self, enabled: bool):
        """Enable/disable gaze detection."""
        self._mutex.lock()
        self.gaze_enabled = enabled
        self._mutex.unlock()

    def set_phone_enabled(self, enabled: bool):
        """Enable/disable phone detection."""
        self._mutex.lock()
        self.phone_enabled = enabled
        self._mutex.unlock()
