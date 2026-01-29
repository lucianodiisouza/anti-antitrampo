"""
Gaze Detector using MediaPipe Face Landmarker (Tasks API)

Detects whether the user is looking at the screen by analyzing
facial landmarks and iris position.
"""

import os
import urllib.request
import numpy as np

# MediaPipe Tasks API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class GazeDetector:
    """Detects if user is looking at the screen using MediaPipe Face Landmarker."""

    # Landmark indices for face mesh (same as before)
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145
    LEFT_IRIS_CENTER = 468

    RIGHT_EYE_OUTER = 362
    RIGHT_EYE_INNER = 263
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374
    RIGHT_IRIS_CENTER = 473

    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

    def __init__(self, horizontal_threshold: float = 0.35, vertical_threshold: float = 0.4):
        """
        Initialize the gaze detector.

        Args:
            horizontal_threshold: Max horizontal deviation from center (0-0.5)
            vertical_threshold: Max vertical deviation from center (0-0.5)
        """
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold

        # Download model if needed
        self._ensure_model()

        # Create FaceLandmarker
        base_options = python.BaseOptions(model_asset_path=self.MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def _ensure_model(self):
        """Download the model file if it doesn't exist."""
        if not os.path.exists(self.MODEL_PATH):
            print(f"[GazeDetector] Baixando modelo de face... ", end="", flush=True)
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)
            print("OK", flush=True)

    def _get_landmark_point(self, landmarks, index: int, img_width: int, img_height: int):
        """Extract a landmark point as (x, y) coordinates."""
        lm = landmarks[index]
        return np.array([lm.x * img_width, lm.y * img_height])

    def _calculate_eye_center(self, landmarks, outer_idx: int, inner_idx: int,
                               top_idx: int, bottom_idx: int,
                               img_width: int, img_height: int):
        """Calculate the center of an eye based on corner landmarks."""
        outer = self._get_landmark_point(landmarks, outer_idx, img_width, img_height)
        inner = self._get_landmark_point(landmarks, inner_idx, img_width, img_height)
        top = self._get_landmark_point(landmarks, top_idx, img_width, img_height)
        bottom = self._get_landmark_point(landmarks, bottom_idx, img_width, img_height)

        center_x = (outer[0] + inner[0]) / 2
        center_y = (top[1] + bottom[1]) / 2

        return np.array([center_x, center_y])

    def _calculate_gaze_ratio(self, iris_center, eye_center, eye_width, eye_height):
        """Calculate how far the iris is from the eye center."""
        if eye_width == 0 or eye_height == 0:
            return 0.5, 0.5

        h_ratio = (iris_center[0] - eye_center[0]) / eye_width + 0.5
        v_ratio = (iris_center[1] - eye_center[1]) / eye_height + 0.5

        return h_ratio, v_ratio

    def detect(self, frame) -> tuple[bool, dict]:
        """
        Detect if the user is looking at the screen.

        Args:
            frame: BGR image from OpenCV (numpy array)

        Returns:
            (is_looking, debug_info)
        """
        debug_info = {
            "face_detected": False,
            "looking_at_screen": False,
            "left_gaze": (0.5, 0.5),
            "right_gaze": (0.5, 0.5),
        }

        if frame is None:
            return False, debug_info

        img_height, img_width = frame.shape[:2]

        # Convert BGR to RGB
        rgb_frame = frame[:, :, ::-1].copy()

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect faces
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks or len(result.face_landmarks) == 0:
            return False, debug_info

        debug_info["face_detected"] = True
        landmarks = result.face_landmarks[0]

        # Check if we have iris landmarks (need at least 478 landmarks)
        if len(landmarks) < 478:
            # No iris tracking, assume looking at screen
            debug_info["looking_at_screen"] = True
            return True, debug_info

        # Get iris positions
        left_iris = self._get_landmark_point(landmarks, self.LEFT_IRIS_CENTER, img_width, img_height)
        right_iris = self._get_landmark_point(landmarks, self.RIGHT_IRIS_CENTER, img_width, img_height)

        # Calculate eye centers
        left_eye_center = self._calculate_eye_center(
            landmarks, self.LEFT_EYE_OUTER, self.LEFT_EYE_INNER,
            self.LEFT_EYE_TOP, self.LEFT_EYE_BOTTOM, img_width, img_height
        )
        right_eye_center = self._calculate_eye_center(
            landmarks, self.RIGHT_EYE_OUTER, self.RIGHT_EYE_INNER,
            self.RIGHT_EYE_TOP, self.RIGHT_EYE_BOTTOM, img_width, img_height
        )

        # Calculate eye dimensions
        left_outer = self._get_landmark_point(landmarks, self.LEFT_EYE_OUTER, img_width, img_height)
        left_inner = self._get_landmark_point(landmarks, self.LEFT_EYE_INNER, img_width, img_height)
        left_top = self._get_landmark_point(landmarks, self.LEFT_EYE_TOP, img_width, img_height)
        left_bottom = self._get_landmark_point(landmarks, self.LEFT_EYE_BOTTOM, img_width, img_height)

        right_outer = self._get_landmark_point(landmarks, self.RIGHT_EYE_OUTER, img_width, img_height)
        right_inner = self._get_landmark_point(landmarks, self.RIGHT_EYE_INNER, img_width, img_height)
        right_top = self._get_landmark_point(landmarks, self.RIGHT_EYE_TOP, img_width, img_height)
        right_bottom = self._get_landmark_point(landmarks, self.RIGHT_EYE_BOTTOM, img_width, img_height)

        left_eye_width = np.linalg.norm(left_outer - left_inner)
        left_eye_height = np.linalg.norm(left_top - left_bottom)
        right_eye_width = np.linalg.norm(right_outer - right_inner)
        right_eye_height = np.linalg.norm(right_top - right_bottom)

        # Calculate gaze ratios
        left_h, left_v = self._calculate_gaze_ratio(
            left_iris, left_eye_center, left_eye_width, left_eye_height
        )
        right_h, right_v = self._calculate_gaze_ratio(
            right_iris, right_eye_center, right_eye_width, right_eye_height
        )

        debug_info["left_gaze"] = (left_h, left_v)
        debug_info["right_gaze"] = (right_h, right_v)

        # Average both eyes
        avg_h = (left_h + right_h) / 2
        avg_v = (left_v + right_v) / 2

        # Check if looking at screen
        h_centered = abs(avg_h - 0.5) < self.horizontal_threshold
        v_centered = abs(avg_v - 0.5) < self.vertical_threshold

        is_looking = h_centered and v_centered
        debug_info["looking_at_screen"] = is_looking

        return is_looking, debug_info

    def close(self):
        """Release resources."""
        if self.landmarker:
            self.landmarker.close()
