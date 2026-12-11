"""Page 3: inspect the real Teklia/IAM-line dataset."""
import random

import pandas as pd
import streamlit as st

from utils import dataset_loader as dl
from utils.recognition import ModelLoadError, recognize_images
from utils.ui import metric_card, page_header, show_image

page_header("🗂️ Dataset Explorer", "Real samples and split sizes from Teklia/IAM-line.")

try:
    ds = dl.load_iam_dataset()
    image_col, text_col = dl.detect_columns(ds)
except Exception as exc:
    st.error(f"Could not load the dataset. Check your internet connection and the `datasets` package.\n\n{exc}")
    st.stop()

sizes = dl.split_sizes(ds)
st.subheader("Dataset information")
st.write(f"**Source:** [huggingface.co/datasets/{dl.DATASET_NAME}](https://huggingface.co/datasets/{dl.DATASET_NAME})")
st.write(f"**Columns:** `{list(next(iter(ds.values())).features)}` → image column `{image_col}`, text column `{text_col}`")

cols = st.columns(len(sizes) + 1)
for col, (name, n) in zip(cols, sizes.items()):
    with col:
        metric_card(f"{name} split", f"{n:,}", "samples")
with cols[-1]:
    metric_card("Total", f"{sum(sizes.values()):,}", "samples")

st.divider()
st.subheader("Sample images")
c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    split = st.selectbox("Split", list(sizes))
with c2:
    n_show = st.slider("Number of samples", 3, 12, 6)
with c3:
    st.write("")
    if st.button("🔀 Show different samples"):
        st.session_state["ds_seed"] = random.randint(0, 10**6)

seed = st.session_state.setdefault("ds_seed", 42)
idx = random.Random(seed).sample(range(sizes[split]), n_show)
rows = [ds[split][int(i)] for i in idx]

for start in range(0, n_show, 3):
    for col, i, row in zip(st.columns(3), idx[start:start + 3], rows[start:start + 3]):
        with col:
            show_image(row[image_col])
            st.caption(f"#{i} · **Ground truth:** {row[text_col]}")

if st.button("🤖 Run TrOCR on these samples"):
    try:
        with st.spinner("Running TrOCR..."):
            preds = recognize_images([r[image_col].convert("RGB") for r in rows])
    except ModelLoadError as exc:
        st.error(str(exc))
    else:
        st.dataframe(
            pd.DataFrame({"Index": idx, "Ground truth": [r[text_col] for r in rows], "TrOCR prediction": preds}),
            use_container_width=True, hide_index=True,
        )
