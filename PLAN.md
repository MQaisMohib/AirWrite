# AirWrite Plan & Progress

## Stack & Environment
- **Python**: 3.12 (`C:\Users\123\AppData\Local\Programs\Python\Python312\python.exe`) in `.venv`
- **Pinned dependencies** (`requirements.txt`, verified compatible on Python 3.12 / Windows):
  - `opencv-python`
  - `mediapipe` (HandLandmarker Tasks API + `hand_landmarker.task` model)
  - `transformers`, `torch`, `pillow`, `numpy` (local `microsoft/trocr-base-handwritten`)
- **Target screen**: 1366x768 (window sized to fit comfortably, e.g. 1320x700)

## Layout (3 Panels)
1. **Camera**: Mirrored webcam feed, fingertip marker, live `(x, y)` coords, active mode/gesture timer
2. **Writing Pattern**: Clean smoothed strokes on a white canvas
3. **Decoded Text**: Large, clear recognized word(s) + status (`Ready`, `Decoding...`, etc.)

## Gestures & Backup Keys
- **Index finger only up**: Write
- **Index + middle up**: Pen up (hover/move)
- **Open palm (1s hold)**: Decode
- **Fist (1s hold)**: Clear
- **Keys**: `Space`/`Enter` = decode, `c` = clear, `z` = undo stroke, `q`/`Esc` = quit

## Core Rules
- Smooth fingertip coordinates (EMA) and filter tiny accidental marks (min movement & stroke length)
- Crop to bounding box + white padding before TrOCR
- Run TrOCR in a background thread so camera stays responsive
- Target single English words first

---

## Phases & Progress
- [x] **Phase 1: Setup, Tracking & Drawing**
  - Create `.venv`, verify & pin compatible package versions in `requirements.txt`, download `hand_landmarker.task`
  - Webcam capture, MediaPipe HandLandmarker index fingertip tracking, smoothed stroke drawing on white canvas, `(x, y)` overlay, `z`/`c`/`q` keys
  - *Stop for testing*
- [x] **Phase 2: Gestures**
  - Finger-state detection (write, pen up, 1s hold open palm -> decode trigger stub, 1s hold fist -> clear)
  - Visual hold-progress indicator
  - *Stop for testing*
- [x] **Phase 3: Recognition (TrOCR)**
  - Load `microsoft/trocr-base-handwritten` locally
  - Crop & pad white canvas, run inference in background worker thread
  - Wire to open-palm gesture and `Space`/`Enter` key
  - *Stop for testing*
- [x] **Phase 4: UI Polish**
  - Fit 3-panel layout cleanly within 1366x768
  - Large clear decoded text panel, crisp status/mode indicators, stroke/noise tuning
  - *Stop for testing*
