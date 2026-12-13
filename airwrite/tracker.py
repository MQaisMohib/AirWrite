"""MediaPipe HandLandmarker wrapper with coordinate smoothing."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class HandTracker:
    """Tracks a single hand using MediaPipe HandLandmarker (VIDEO mode)."""

    def __init__(
        self,
        model_path: str,
        smooth_alpha: float = 0.35,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._alpha = smooth_alpha
        self._smooth_pt: Optional[tuple[float, float]] = None

    def process(
        self, frame_bgr, timestamp_ms: int, canvas_size: tuple[int, int]
    ) -> tuple[Optional[list], Optional[tuple[int, int]]]:
        """Run hand landmark detection and return (landmarks, smoothed_index_tip_xy)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            self._smooth_pt = None
            return None, None

        landmarks = result.hand_landmarks[0]
        tip = landmarks[8]  # Index fingertip
        w, h = canvas_size
        raw_x = max(0.0, min(float(w - 1), tip.x * w))
        raw_y = max(0.0, min(float(h - 1), tip.y * h))

        if self._smooth_pt is None:
            sx, sy = raw_x, raw_y
        else:
            sx = self._alpha * raw_x + (1.0 - self._alpha) * self._smooth_pt[0]
            sy = self._alpha * raw_y + (1.0 - self._alpha) * self._smooth_pt[1]

        self._smooth_pt = (sx, sy)
        return landmarks, (int(round(sx)), int(round(sy)))

    def reset_smoothing(self) -> None:
        """Reset exponential moving average state."""
        self._smooth_pt = None

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()


def is_index_extended(landmarks) -> bool:
    """Return True when the index finger is clearly extended upward."""
    # Landmark 8 (tip) above 6 (PIP) in image coordinates
    return landmarks[8].y < landmarks[6].y - 0.02


def distance(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
