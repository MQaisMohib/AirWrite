"""AirWrite — Write in the air with your index finger and convert to typed text."""

from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

from airwrite.canvas import DrawingCanvas
from airwrite.gestures import Gesture, HoldGestureTracker, classify_gesture
from airwrite.recognizer import TextRecognizer
from airwrite.tracker import HandTracker

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task")

# Window dimensions sized to fit comfortably on a 1366x768 screen (1280x670)
PANEL_W = 616
PANEL_H = 416
HEADER_H = 28
TEXT_PANEL_H = 156
GAP = 16

BG_COLOR = (232, 236, 241)
BORDER_COLOR = (190, 196, 206)
HEADER_BG = (45, 52, 64)
HEADER_FG = (240, 244, 248)

GESTURE_LABELS = {
    Gesture.WRITE: ("WRITE", (0, 175, 0)),
    Gesture.PEN_UP: ("PEN UP", (210, 130, 0)),
    Gesture.OPEN_PALM: ("PALM (HOLD 1s TO DECODE)", (180, 110, 0)),
    Gesture.FIST: ("FIST (HOLD 1s TO CLEAR)", (0, 60, 210)),
    Gesture.NONE: ("IDLE", (110, 118, 130)),
}


def _draw_panel_frame(
    board: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    content: np.ndarray | None = None,
) -> None:
    """Draw a titled panel with a clean border."""
    cv2.rectangle(board, (x, y), (x + w, y + HEADER_H), HEADER_BG, -1)
    cv2.putText(
        board,
        title,
        (x + 12, y + 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        HEADER_FG,
        1,
        cv2.LINE_AA,
    )
    if content is not None:
        board[y + HEADER_H : y + HEADER_H + h, x : x + w] = content
    else:
        cv2.rectangle(board, (x, y + HEADER_H), (x + w, y + HEADER_H + h), (255, 255, 255), -1)
    cv2.rectangle(board, (x, y), (x + w, y + HEADER_H + h), BORDER_COLOR, 2)


def compose_window(
    cam_panel: np.ndarray,
    canvas_panel: np.ndarray,
    tip_xy: tuple[int, int] | None,
    decoded_text: str,
    status_text: str,
) -> np.ndarray:
    """Compose the 3-panel AirWrite UI fitting within 1366x768."""
    total_w = PANEL_W * 2 + GAP * 3
    total_h = (HEADER_H + PANEL_H) + (HEADER_H + TEXT_PANEL_H) + GAP * 3
    board = np.full((total_h, total_w, 3), BG_COLOR, dtype=np.uint8)

    coord_str = f"({tip_xy[0]}, {tip_xy[1]})" if tip_xy else "No hand"
    _draw_panel_frame(board, GAP, GAP, PANEL_W, PANEL_H, f"CAMERA  |  {coord_str}", cam_panel)

    x2 = GAP * 2 + PANEL_W
    _draw_panel_frame(board, x2, GAP, PANEL_W, PANEL_H, "WRITING PATTERN", canvas_panel)

    y3 = GAP * 2 + HEADER_H + PANEL_H
    w3 = PANEL_W * 2 + GAP
    _draw_panel_frame(board, GAP, y3, w3, TEXT_PANEL_H, f"DECODED TEXT  |  {status_text}")

    body_y = y3 + HEADER_H
    if decoded_text:
        scale = 2.2
        thickness = 4
        while scale > 0.9:
            (tw, th), _ = cv2.getTextSize(
                decoded_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
            )
            if tw <= w3 - 48:
                break
            scale -= 0.2
            thickness = max(2, thickness - 1)
        tx = GAP + max(24, (w3 - tw) // 2)
        ty = body_y + (TEXT_PANEL_H - 22 + th) // 2
        cv2.putText(
            board,
            decoded_text,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 24, 32),
            thickness,
            cv2.LINE_AA,
        )
    else:
        placeholder = "Write a word in the air, then hold Open Palm (1s) or press Space"
        cv2.putText(
            board,
            placeholder,
            (GAP + 24, body_y + 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (150, 156, 166),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        board,
        "Gestures: Index=Write | Index+Middle=Pen Up | Palm 1s=Decode | Fist 1s=Clear   ||   Keys: Space/Enter=Decode | z=Undo | c=Clear | q=Quit",
        (GAP + 14, body_y + TEXT_PANEL_H - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (110, 118, 130),
        1,
        cv2.LINE_AA,
    )
    return board


def _draw_cam_overlays(
    cam_panel: np.ndarray,
    tip_xy: tuple[int, int] | None,
    gesture: Gesture,
    hold_progress: float,
) -> None:
    """Draw fingertip marker, mode badge, and hold-progress bar on camera panel."""
    label, color = GESTURE_LABELS[gesture]
    cv2.rectangle(cam_panel, (10, 10), (16 + len(label) * 11, 38), (25, 28, 34), -1)
    cv2.putText(
        cam_panel,
        label,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        color if gesture != Gesture.NONE else (210, 215, 222),
        2,
        cv2.LINE_AA,
    )

    if tip_xy is not None:
        dot_color = (0, 210, 0) if gesture == Gesture.WRITE else (0, 165, 255)
        cv2.circle(cam_panel, tip_xy, 8, dot_color, -1, cv2.LINE_AA)
        cv2.circle(cam_panel, tip_xy, 10, (255, 255, 255), 1, cv2.LINE_AA)

    if hold_progress > 0.0:
        bar_label = "DECODE" if gesture == Gesture.OPEN_PALM else "CLEAR"
        bar_color = (220, 130, 0) if gesture == Gesture.OPEN_PALM else (0, 70, 220)
        x, y, w, h = 10, 46, 180, 14
        cv2.rectangle(cam_panel, (x, y), (x + w, y + h), (35, 38, 44), -1)
        cv2.rectangle(cam_panel, (x, y), (x + int(w * hold_progress), y + h), bar_color, -1)
        cv2.rectangle(cam_panel, (x, y), (x + w, y + h), (220, 220, 220), 1)
        cv2.putText(
            cam_panel,
            f"{bar_label} {int(hold_progress * 100)}%",
            (x + w + 8, y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            bar_color,
            2,
            cv2.LINE_AA,
        )


def _trigger_decode(canvas: DrawingCanvas, recognizer: TextRecognizer) -> str:
    """Render thicker cropped/padded image and submit to background TrOCR."""
    if not canvas.has_ink():
        return "Nothing drawn to decode"
    if recognizer.load_error:
        return f"TrOCR load error: {recognizer.load_error}"
    if not recognizer.is_ready:
        return "TrOCR still loading, please wait..."
    if recognizer.is_busy:
        return "Decoding already in progress..."
    img = canvas.render_for_ocr(ocr_thickness=14, pad_px=40)
    if img is None:
        return "Nothing drawn to decode"
    recognizer.submit(img)
    return "Decoding..."


def main() -> int:
    if not os.path.exists(MODEL_PATH):
        print(f"Missing MediaPipe model: {MODEL_PATH}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam (index 0).", file=sys.stderr)
        return 1

    tracker = HandTracker(MODEL_PATH)
    canvas = DrawingCanvas(width=PANEL_W, height=PANEL_H)
    hold_tracker = HoldGestureTracker(hold_seconds=1.0)
    recognizer = TextRecognizer()

    decoded_text = ""
    status_text = "Loading TrOCR-small..."
    announced_ready = False
    window_name = "AirWrite"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    start_time = time.monotonic()

    try:
        while True:
            if not announced_ready:
                if recognizer.load_error:
                    status_text = f"TrOCR error: {recognizer.load_error}"
                    announced_ready = True
                elif recognizer.is_ready:
                    status_text = "Ready"
                    announced_ready = True

            ocr_res = recognizer.poll_result()
            if ocr_res is not None:
                text, err = ocr_res
                if err:
                    status_text = f"Decode error: {err}"
                elif text:
                    decoded_text = text
                    status_text = "Decoded"
                else:
                    status_text = "No text recognized — try writing larger"

            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            cam_panel = cv2.resize(frame, (PANEL_W, PANEL_H))
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            landmarks, tip_xy = tracker.process(
                cam_panel, timestamp_ms, (PANEL_W, PANEL_H)
            )
            gesture = classify_gesture(landmarks)
            hold_progress, triggered = hold_tracker.update(gesture)

            drawing = gesture == Gesture.WRITE and tip_xy is not None
            if drawing:
                canvas.add_point(tip_xy)
            else:
                canvas.end_stroke()

            if triggered == "CLEAR":
                canvas.clear()
                decoded_text = ""
                status_text = "Cleared"
            elif triggered == "DECODE":
                status_text = _trigger_decode(canvas, recognizer)

            _draw_cam_overlays(cam_panel, tip_xy, gesture, hold_progress)

            show_cursor = tip_xy if gesture in (Gesture.WRITE, Gesture.PEN_UP) else None
            canvas_panel = canvas.render(cursor=show_cursor, drawing=drawing)
            board = compose_window(
                cam_panel, canvas_panel, tip_xy, decoded_text, status_text
            )
            cv2.imshow(window_name, board)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                canvas.clear()
                decoded_text = ""
                status_text = "Cleared"
            elif key == ord("z"):
                if canvas.undo():
                    status_text = "Undid last stroke"
            elif key in (13, 32):
                status_text = _trigger_decode(canvas, recognizer)
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
