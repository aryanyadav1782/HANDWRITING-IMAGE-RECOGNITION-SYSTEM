"""CER / WER / exact-match evaluation on real IAM-line test samples."""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import jiwer
import numpy as np

from utils import preprocessing as prep
from utils.recognition import MODEL_NAME, recognize_images

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
RESULTS_FILE = OUTPUT_DIR / "evaluation_results.json"
CONDITIONS = ["Original", "Blurred", "Noisy", "Enhanced", "Blurred → Enhanced", "Noisy → Enhanced"]


def compute_metrics(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level CER and WER (JiWER) plus exact-match rate."""
    exact = float(np.mean([r.strip() == h.strip() for r, h in zip(refs, hyps)]))
    return {
        "CER": float(jiwer.cer(refs, hyps)),
        "WER": float(jiwer.wer(refs, hyps)),
        "Exact Match": exact,
    }


def _condition_images(img, technique: str, seed: int) -> dict:
    blurred = prep.blur_image(img)
    noisy = prep.add_noise(img, seed=seed)
    enh = lambda x: prep.apply_enhancement(x, technique)
    return {
        "Original": img,
        "Blurred": blurred,
        "Noisy": noisy,
        "Enhanced": enh(img),
        "Blurred → Enhanced": enh(blurred),
        "Noisy → Enhanced": enh(noisy),
    }


def run_evaluation(
    split_ds,
    image_col: str,
    text_col: str,
    split_name: str,
    n_samples: int,
    technique: str,
    seed: int = 42,
    batch_size: int = 8,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> dict:
    """Run TrOCR on the SAME samples under every condition and score the output."""
    rng = random.Random(seed)
    indices = rng.sample(range(len(split_ds)), min(n_samples, len(split_ds)))

    refs, per_cond_images = [], {c: [] for c in CONDITIONS}
    kept_indices = []
    for i in indices:
        row = split_ds[int(i)]
        text = (row[text_col] or "").strip()
        if not text:  # JiWER cannot score empty references
            continue
        refs.append(text)
        kept_indices.append(int(i))
        for cond, im in _condition_images(row[image_col].convert("RGB"), technique, seed + int(i)).items():
            per_cond_images[cond].append(im)
    if not refs:
        raise ValueError("No usable samples with non-empty ground-truth text.")

    predictions, metrics = {}, {}
    for ci, cond in enumerate(CONDITIONS):
        def cb(done, total, ci=ci, cond=cond):
            if progress_callback:
                progress_callback((ci + done / total) / len(CONDITIONS), f"{cond}: {done}/{total}")

        hyps = recognize_images(per_cond_images[cond], batch_size=batch_size, progress_callback=cb)
        predictions[cond] = hyps
        metrics[cond] = compute_metrics(refs, hyps)

    results = {
        "meta": {
            "model": MODEL_NAME,
            "dataset": "Teklia/IAM-line",
            "split": split_name,
            "num_samples": len(refs),
            "enhancement": technique,
            "seed": seed,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        "metrics": metrics,
        "samples": {"index": kept_indices, "reference": refs, "predictions": predictions},
    }
    save_results(results)
    return results


def save_results(results: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def load_results() -> dict | None:
    """Return the last REAL evaluation run from disk, or None."""
    if not RESULTS_FILE.exists():
        return None
    try:
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
