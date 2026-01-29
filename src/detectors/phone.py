"""
Phone Detector using YOLOv8

Detects cell phones in the frame using the YOLOv8 model
pre-trained on COCO dataset.
"""

from ultralytics import YOLO


class PhoneDetector:
    """Detects cell phones in video frames using YOLOv8."""

    # COCO class ID for cell phone
    CELL_PHONE_CLASS_ID = 67

    def __init__(self, confidence_threshold: float = 0.5, model_name: str = "yolov8n.pt"):
        """
        Initialize the phone detector.

        Args:
            confidence_threshold: Minimum confidence to consider a detection valid
            model_name: YOLOv8 model to use (yolov8n.pt is fastest)
        """
        self.confidence_threshold = confidence_threshold

        # Load YOLOv8 model (downloads automatically on first use)
        self.model = YOLO(model_name)

        # Set model to only detect cell phones for better performance
        # This filters results after detection
        self.target_classes = [self.CELL_PHONE_CLASS_ID]

    def detect(self, frame) -> tuple[bool, dict]:
        """
        Detect if there's a cell phone in the frame.

        Args:
            frame: BGR image from OpenCV (numpy array)

        Returns:
            (phone_detected, debug_info) where:
            - phone_detected: True if a cell phone is detected
            - debug_info: Dictionary with detection details for UI display
        """
        debug_info = {
            "phone_detected": False,
            "detections": [],
            "confidence": 0.0,
            "bbox": None,
        }

        if frame is None:
            return False, debug_info

        # Run inference with verbose=False to suppress output
        results = self.model(
            frame,
            classes=self.target_classes,
            verbose=False,
            conf=self.confidence_threshold,
        )

        # Process results
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                if class_id == self.CELL_PHONE_CLASS_ID and confidence >= self.confidence_threshold:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    detection = {
                        "class_id": class_id,
                        "confidence": confidence,
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    }

                    debug_info["detections"].append(detection)

                    # Update with highest confidence detection
                    if confidence > debug_info["confidence"]:
                        debug_info["confidence"] = confidence
                        debug_info["bbox"] = detection["bbox"]
                        debug_info["phone_detected"] = True

        return debug_info["phone_detected"], debug_info

    def close(self):
        """Release resources."""
        # YOLO doesn't require explicit cleanup
        pass
