"""Hand gesture classification and 1-second hold timer logic."""

from __future__ import annotations

import time
from enum import Enum
from typing import Optional


class Gesture(str, Enum):
    NONE = "NONE"
    WRITE = "WRITE"
    PEN_UP = "PEN_UP"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"


def _finger_up(landmarks, tip_idx: int, pip_idx: int, margin: float = 0.018) -> bool:
    """Return True if a finger is extended (tip clearly above PIP)."""
    return landmarks[tip_idx].y < landmarks[pip_idx].y - margin


def _finger_down(landmarks, tip_idx: int, pip_idx: int, margin: float = 0.005) -> bool:
    """Return True if a finger is curled (tip at or below PIP)."""
    return landmarks[tip_idx].y > landmarks[pip_idx].y - margin


def classify_gesture(landmarks) -> Gesture:
    """Classify hand landmarks into WRITE, PEN_UP, OPEN_PALM, FIST, or NONE."""
    if landmarks is None:
        return Gesture.NONE

    idx_up = _finger_up(landmarks, 8, 6)
    mid_up = _finger_up(landmarks, 12, 10)
    rng_up = _finger_up(landmarks, 16, 14)
    pnk_up = _finger_up(landmarks, 20, 18)

    if idx_up and mid_up and rng_up and pnk_up:
        return Gesture.OPEN_PALM

    idx_dn = _finger_down(landmarks, 8, 6)
    mid_dn = _finger_down(landmarks, 12, 10)
    rng_dn = _finger_down(landmarks, 16, 14)
    pnk_dn = _finger_down(landmarks, 20, 18)

    if idx_dn and mid_dn and rng_dn and pnk_dn:
        return Gesture.FIST

    if idx_up and mid_up and rng_dn and pnk_dn:
        return Gesture.PEN_UP

    if idx_up and mid_dn and rng_dn and pnk_dn:
        return Gesture.WRITE

    return Gesture.NONE


class HoldGestureTracker:
    """Tracks 1-second continuous holds for OPEN_PALM (decode) and FIST (clear)."""

    def __init__(self, hold_seconds: float = 1.0) -> None:
        self.hold_seconds = hold_seconds
        self._active_gesture: Gesture = Gesture.NONE
        self._start_time: float = 0.0
        self._fired: bool = False

    def update(self, gesture: Gesture, now: Optional[float] = None) -> tuple[float, Optional[str]]:
        """Return (hold_progress 0..1, triggered_action 'DECODE'|'CLEAR'|None)."""
        if now is None:
            now = time.monotonic()

        if gesture not in (Gesture.OPEN_PALM, Gesture.FIST):
            self._active_gesture = Gesture.NONE
            self._fired = False
            return 0.0, None

        if gesture != self._active_gesture:
            self._active_gesture = gesture
            self._start_time = now
            self._fired = False
            return 0.0, None

        elapsed = now - self._start_time
        progress = min(1.0, elapsed / self.hold_seconds)

        if elapsed >= self.hold_seconds and not self._fired:
            self._fired = True
            action = "DECODE" if gesture == Gesture.OPEN_PALM else "CLEAR"
            return 1.0, action

        return progress, None
