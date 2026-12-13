"""Stroke-based white drawing canvas with noise filtering."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
from PIL import Image


class DrawingCanvas:
    """Stores smoothed strokes and filters tiny accidental marks."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        min_step_px: float = 3.0,
        min_stroke_length_px: float = 14.0,
        stroke_thickness: int = 6,
    ) -> None:
        self.width = width
        self.height = height
        self.min_step_px = min_step_px
        self.min_stroke_length_px = min_stroke_length_px
        self.stroke_thickness = stroke_thickness
        self._strokes: list[list[tuple[int, int]]] = []
        self._current: list[tuple[int, int]] = []

    def add_point(self, pt: tuple[int, int]) -> None:
        """Append a point to the active stroke if it moved beyond min_step_px."""
        if not self._current:
            self._current.append(pt)
            return
        last = self._current[-1]
        if math.hypot(pt[0] - last[0], pt[1] - last[1]) >= self.min_step_px:
            self._current.append(pt)

    def end_stroke(self) -> None:
        """Commit the active stroke if it is long enough, else discard it."""
        if len(self._current) >= 2:
            total_len = sum(
                math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip(self._current, self._current[1:])
            )
            if total_len >= self.min_stroke_length_px:
                self._strokes.append(self._current)
        self._current = []

    def undo(self) -> bool:
        """Remove the last committed stroke."""
        self._current = []
        if self._strokes:
            self._strokes.pop()
            return True
        return False

    def clear(self) -> None:
        """Clear all strokes."""
        self._strokes.clear()
        self._current.clear()

    def has_ink(self) -> bool:
        """Return True if there is at least one committed or active stroke."""
        return bool(self._strokes or len(self._current) >= 2)

    def render(self, cursor: tuple[int, int] | None = None, drawing: bool = False) -> np.ndarray:
        """Render all strokes onto a clean white BGR canvas."""
        canvas = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
        for stroke in self._strokes:
            self._draw_polyline(canvas, stroke)
        if len(self._current) >= 2:
            self._draw_polyline(canvas, self._current)
        if cursor is not None:
            color = (0, 140, 0) if drawing else (180, 100, 0)
            cv2.circle(canvas, cursor, 6, color, -1, cv2.LINE_AA)
        return canvas

    def render_for_ocr(
        self, ocr_thickness: int = 14, pad_px: int = 40
    ) -> Optional[Image.Image]:
        """Render thicker strokes, crop to ink bounds, and pad with white margin."""
        all_strokes = list(self._strokes)
        if len(self._current) >= 2:
            all_strokes.append(self._current)
        if not all_strokes:
            return None

        img = np.full((self.height, self.width), 255, dtype=np.uint8)
        for stroke in all_strokes:
            arr = np.array(stroke, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [arr], False, 0, ocr_thickness, cv2.LINE_AA)

        coords = cv2.findNonZero(255 - img)
        if coords is None:
            return None
        x, y, w, h = cv2.boundingRect(coords)
        cropped = img[y : y + h, x : x + w]

        pad = max(pad_px, int(0.15 * max(w, h)))
        padded = cv2.copyMakeBorder(
            cropped, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)

    def _draw_polyline(self, img: np.ndarray, pts: list[tuple[int, int]]) -> None:
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [arr], False, (20, 20, 20), self.stroke_thickness, cv2.LINE_AA)
