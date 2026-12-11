"""Image loading, OpenCV enhancement, and synthetic degradation helpers."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

TECHNIQUES = [
    "None (original)",
    "Grayscale",
    "Denoise",
    "CLAHE (contrast)",
    "Sharpen",
    "Adaptive threshold",
    "Combined (Denoise + CLAHE + Sharpen)",
]


class ImageLoadError(Exception):
    """Raised when an uploaded file is not a readable image."""


def load_image(file) -> Image.Image:
    """Open an uploaded file / path as an RGB PIL image (EXIF rotation applied)."""
    try:
        img = Image.open(file)
        img.load()
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"Could not read this file as an image: {exc}") from exc


def _to_gray(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr


def _gray_to_pil(gray: np.ndarray) -> Image.Image:
    # TrOCR expects 3-channel input, so grayscale results are stored as RGB.
    return Image.fromarray(gray).convert("RGB")


# ---- individual techniques (all take / return a uint8 grayscale array) ----
def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def clahe(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def sharpen(gray: np.ndarray) -> np.ndarray:
    """Unsharp mask: counteracts mild blur."""
    soft = cv2.GaussianBlur(gray, (0, 0), sigmaX=2)
    return cv2.addWeighted(gray, 1.6, soft, -0.6, 0)


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def apply_enhancement(img: Image.Image, technique: str) -> Image.Image:
    """Apply one named technique and return an RGB PIL image."""
    if technique == "None (original)":
        return img
    gray = _to_gray(np.array(img.convert("RGB")))
    if technique == "Grayscale":
        out = gray
    elif technique == "Denoise":
        out = denoise(gray)
    elif technique == "CLAHE (contrast)":
        out = clahe(gray)
    elif technique == "Sharpen":
        out = sharpen(gray)
    elif technique == "Adaptive threshold":
        out = adaptive_threshold(gray)
    elif technique.startswith("Combined"):
        out = sharpen(clahe(denoise(gray)))
    else:
        raise ValueError(f"Unknown technique: {technique}")
    return _gray_to_pil(out)


# ---- synthetic degradation (used only by the evaluation page) ----
def blur_image(img: Image.Image, ksize: int = 9, sigma: float = 3.0) -> Image.Image:
    arr = cv2.GaussianBlur(np.array(img.convert("RGB")), (ksize, ksize), sigma)
    return Image.fromarray(arr)


def add_noise(img: Image.Image, sigma: float = 25.0, seed: int = 0) -> Image.Image:
    """Additive Gaussian noise; seeded so every run uses identical noisy images."""
    rng = np.random.default_rng(seed)
    arr = np.array(img.convert("RGB")).astype(np.float32)
    arr += rng.normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# ---- optional: split a multi-line page into single lines ----
def segment_lines(img: Image.Image, min_height: int = 12) -> list[Image.Image]:
    """Very simple horizontal-projection line splitter.

    TrOCR reads ONE line of text at a time, so multi-line images must be
    split first. Returns [img] unchanged if fewer than two lines are found.
    """
    gray = _to_gray(np.array(img.convert("RGB")))
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    ink_rows = (bw > 0).sum(axis=1) > max(2, 0.005 * w)

    runs, start = [], None
    for y, has_ink in enumerate(ink_rows):
        if has_ink and start is None:
            start = y
        elif not has_ink and start is not None:
            runs.append([start, y])
            start = None
    if start is not None:
        runs.append([start, h])

    # merge runs separated by tiny gaps (e.g. dots on i/j, descenders)
    merged = []
    gap = max(4, h // 80)
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    lines = []
    pad = 8
    for y0, y1 in merged:
        if y1 - y0 >= min_height:
            lines.append(img.crop((0, max(0, y0 - pad), w, min(h, y1 + pad))))
    return lines if len(lines) >= 2 else [img]
