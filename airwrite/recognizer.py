"""Background-threaded local TrOCR handwriting recognizer."""

from __future__ import annotations

import re
import threading
from typing import Optional

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_ID = "microsoft/trocr-small-handwritten"


class TextRecognizer:
    """Loads TrOCR-small and runs inference asynchronously without blocking the UI."""

    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self._lock = threading.Lock()
        self._processor: Optional[TrOCRProcessor] = None
        self._model: Optional[VisionEncoderDecoderModel] = None
        self._ready = False
        self._busy = False
        self._load_error: Optional[str] = None
        self._pending_result: Optional[tuple[str, Optional[str]]] = None

        loader = threading.Thread(target=self._load_model, daemon=True)
        loader.start()

    def _load_model(self) -> None:
        try:
            processor = TrOCRProcessor.from_pretrained(self.model_id)
            model = VisionEncoderDecoderModel.from_pretrained(self.model_id)
            model.eval()
            with self._lock:
                self._processor = processor
                self._model = model
                self._ready = True
        except Exception as exc:
            with self._lock:
                self._load_error = str(exc)

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def load_error(self) -> Optional[str]:
        with self._lock:
            return self._load_error

    def submit(self, image: Image.Image) -> bool:
        """Start async recognition on image. Returns False if not ready or busy."""
        with self._lock:
            if not self._ready or self._busy:
                return False
            self._busy = True

        worker = threading.Thread(target=self._infer, args=(image,), daemon=True)
        worker.start()
        return True

    def _infer(self, image: Image.Image) -> None:
        try:
            with torch.no_grad():
                pixel_values = self._processor(
                    images=image, return_tensors="pt"
                ).pixel_values
                generated_ids = self._model.generate(pixel_values, max_new_tokens=24)
                raw_text = self._processor.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0]
                text = _clean_word(raw_text)
            with self._lock:
                self._pending_result = (text, None)
                self._busy = False
        except Exception as exc:
            with self._lock:
                self._pending_result = ("", str(exc))
                self._busy = False

    def poll_result(self) -> Optional[tuple[str, Optional[str]]]:
        """Return (text, error) if an inference just finished, else None."""
        with self._lock:
            res = self._pending_result
            self._pending_result = None
            return res


def _clean_word(text: str) -> str:
    """Remove stray punctuation and collapse extra whitespace."""
    cleaned = re.sub(r"[^A-Za-z0-9'\-\s]", "", text)
    return re.sub(r"\s+", " ", cleaned).strip()
