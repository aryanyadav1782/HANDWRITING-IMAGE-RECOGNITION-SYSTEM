"""TrOCR handwriting recognition (real inference, model cached once)."""
from __future__ import annotations

from typing import Callable, Optional

import streamlit as st
from PIL import Image

MODEL_NAME = "microsoft/trocr-base-handwritten"


class ModelLoadError(Exception):
    """Raised when the TrOCR weights cannot be loaded."""


@st.cache_resource(show_spinner="Loading TrOCR model (first run downloads ~1.3 GB)...")
def load_model():
    """Load processor + model once per server process."""
    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
        model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    except Exception as exc:  # network, disk, missing package, corrupt cache ...
        raise ModelLoadError(
            f"Could not load '{MODEL_NAME}'. Check your internet connection (needed on "
            f"the first run), free disk space, and that torch/transformers are installed. "
            f"Details: {exc}"
        ) from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return processor, model, device


def get_device() -> str:
    return load_model()[2]


def recognize_images(
    images: list[Image.Image],
    batch_size: int = 8,
    num_beams: int = 4,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> list[str]:
    """Run TrOCR on a list of single-line images and return the decoded text."""
    import torch

    processor, model, device = load_model()
    results: list[str] = []
    total = len(images)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            batch = [im.convert("RGB") for im in images[start : start + batch_size]]
            pixel_values = processor(images=batch, return_tensors="pt").pixel_values.to(device)
            ids = model.generate(pixel_values, num_beams=num_beams, max_new_tokens=128)
            results.extend(t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True))
            if progress_callback:
                progress_callback(min(start + batch_size, total), total)
    return results
