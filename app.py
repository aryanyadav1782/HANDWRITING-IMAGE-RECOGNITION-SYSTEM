"""InkVision AI - entry point (Home page + navigation)."""
import streamlit as st

st.set_page_config(page_title="InkVision AI", page_icon="✍️", layout="wide")

from utils.ui import apply_style, info_card, page_header  # noqa: E402

apply_style()


def home_page() -> None:
    page_header(
        "✍️ InkVision AI",
        "Intelligent handwriting enhancement &amp; recognition - turn handwritten images into editable text.",
    )

    st.subheader("Introduction")
    st.write(
        "InkVision AI converts images of handwritten text into digital text using the pretrained "
        "**microsoft/trocr-base-handwritten** model. Blurry, noisy or low-contrast images can first be "
        "improved with classic OpenCV techniques, and the whole system is evaluated honestly on the "
        "**IAM-line** dataset using CER, WER and exact-match rate."
    )

    st.subheader("Project objectives")
    c1, c2, c3 = st.columns(3)
    with c1:
        info_card("Recognize", "Convert handwritten line images into editable text with real TrOCR inference.")
    with c2:
        info_card("Enhance", "Improve readability with grayscale, denoising, CLAHE, sharpening and thresholding.")
    with c3:
        info_card("Evaluate", "Measure CER, WER and exact match on real IAM-line test samples - no fake numbers.")

    st.subheader("How it works")
    steps = [
        ("1 · Upload", "PNG / JPG / JPEG handwriting image."),
        ("2 · Enhance", "Choose an OpenCV technique and compare side by side."),
        ("3 · Recognize", "TrOCR (Vision Transformer + text decoder) reads the text."),
        ("4 · Edit", "Correct the prediction in a text box."),
        ("5 · Download", "Save the final text as a .txt file."),
    ]
    for col, (t, b) in zip(st.columns(len(steps)), steps):
        with col:
            info_card(t, b)

    st.info(
        "💡 TrOCR reads **one line of text** at a time. For best results upload a cropped single line, "
        "or tick *split into lines* on the recognition page for multi-line images."
    )

    if st.button("🚀 Start Recognition", type="primary"):
        st.switch_page("pages/1_Recognition.py")


st.sidebar.markdown("### ✍️ InkVision AI")
pg = st.navigation(
    [
        st.Page(home_page, title="Home", icon="🏠", default=True),
        st.Page("pages/1_Recognition.py", title="Handwriting Recognition", icon="✍️"),
        st.Page("pages/2_Dataset_Explorer.py", title="Dataset Explorer", icon="🗂️"),
        st.Page("pages/3_Model_Evaluation.py", title="Model Evaluation", icon="📊"),
    ]
)
pg.run()
