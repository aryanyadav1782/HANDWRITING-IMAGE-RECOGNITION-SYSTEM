"""Teklia/IAM-line dataset access (cached)."""
from __future__ import annotations

import streamlit as st

DATASET_NAME = "Teklia/IAM-line"
TEXT_CANDIDATES = ["text", "transcription", "label", "sentence", "ground_truth"]


@st.cache_resource(show_spinner="Loading IAM-line dataset (cached after the first download)...")
def load_iam_dataset():
    """Download once; the Hugging Face cache + Streamlit cache avoid repeats."""
    from datasets import load_dataset

    return load_dataset(DATASET_NAME)


def split_sizes(ds) -> dict[str, int]:
    return {name: len(split) for name, split in ds.items()}


def detect_columns(ds) -> tuple[str, str]:
    """Return (image_column, text_column) by inspecting the real features."""
    split = next(iter(ds.values()))
    features = split.features
    image_col = next(
        (n for n, f in features.items() if f.__class__.__name__ == "Image"),
        "image" if "image" in features else None,
    )
    text_col = next((c for c in TEXT_CANDIDATES if c in features), None)
    if text_col is None:  # fall back to the first string column
        text_col = next(
            (n for n, f in features.items() if getattr(f, "dtype", None) == "string"), None
        )
    if image_col is None or text_col is None:
        raise ValueError(f"Could not find image/text columns in features: {list(features)}")
    return image_col, text_col


def find_split(ds, *names: str) -> str | None:
    """Find a split by any of several names (e.g. 'validation' or 'val')."""
    for n in names:
        if n in ds:
            return n
    return None
