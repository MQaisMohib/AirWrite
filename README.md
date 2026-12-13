# AirWrite

Write in the air with your index finger using a laptop webcam and convert strokes to typed text locally with MediaPipe HandLandmarker and TrOCR-small.

## Setup (Windows, Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download `hand_landmarker.task` into `models\hand_landmarker.task` from MediaPipe's model bucket if not already present.

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

## Controls
- **Index finger up**: Write
- **Index + middle up**: Pen up (move without drawing)
- **Open palm (hold 1s)** or `Space` / `Enter`: Decode written word
- **Fist (hold 1s)** or `c`: Clear canvas
- `z`: Undo last stroke
- `q` / `Esc`: Quit
