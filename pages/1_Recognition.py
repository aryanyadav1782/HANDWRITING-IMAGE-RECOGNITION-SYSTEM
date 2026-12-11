"""Page 2: upload -> enhance -> recognize -> edit -> download."""
import streamlit as st

from utils import preprocessing as prep
from utils.recognition import ModelLoadError, get_device, recognize_images
from utils.ui import metric_card, page_header, show_image

page_header("✍️ Handwriting Recognition", "Upload an image, enhance it, and let TrOCR read it.")

uploaded = st.file_uploader("Upload a handwritten image", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a PNG, JPG or JPEG image to begin.")
    st.stop()

try:
    image = prep.load_image(uploaded)
except prep.ImageLoadError as exc:
    st.error(str(exc))
    st.stop()

# --- image info cards ---
c1, c2, c3 = st.columns(3)
with c1:
    metric_card("Dimensions", f"{image.width} × {image.height}", "pixels (W × H)")
with c2:
    metric_card("File size", f"{uploaded.size / 1024:.1f} KB", uploaded.name)
with c3:
    metric_card("Format", (uploaded.type or "image").split("/")[-1].upper(), "uploaded file type")

st.write("")
opt1, opt2 = st.columns([2, 1])
with opt1:
    technique = st.selectbox(
        "Enhancement technique", prep.TECHNIQUES, index=len(prep.TECHNIQUES) - 1,
        help="The image sent to TrOCR is the enhanced one. Choose 'None' to use the original.",
    )
with opt2:
    multiline = st.checkbox("Split into lines (multi-line image)", value=False,
                            help="TrOCR reads one text line at a time.")

enhanced = prep.apply_enhancement(image, technique)

left, right = st.columns(2)
with left:
    st.markdown("**Original**")
    show_image(image)
with right:
    st.markdown(f"**Enhanced - {technique}**")
    show_image(enhanced)

if st.button("🔍 Recognize Text", type="primary"):
    try:
        with st.spinner("Running TrOCR... (the first run loads the model)"):
            lines = prep.segment_lines(image) if multiline else [image]
            lines = [prep.apply_enhancement(l, technique) for l in lines]
            texts = recognize_images(lines)
    except ModelLoadError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Recognition failed: {exc}")
    else:
        pred = "\n".join(texts)
        st.session_state["prediction"] = pred
        st.session_state["edited_text"] = pred  # set BEFORE the text_area is created
        st.session_state["pred_info"] = f"{uploaded.name} · {technique} · {len(lines)} line(s) · {get_device().upper()}"

if "prediction" in st.session_state:
    st.divider()
    st.subheader("Recognized text")
    st.caption(f"Source: {st.session_state['pred_info']}")
    if not st.session_state["prediction"].strip():
        st.warning("The model returned empty text. Try another enhancement or a cleaner crop.")
    st.text_area("Edit the text if needed", key="edited_text", height=180)
    d1, d2 = st.columns([1, 3])
    with d1:
        st.download_button("⬇️ Download as TXT", data=st.session_state["edited_text"],
                           file_name="recognized_text.txt", mime="text/plain")
    with d2:
        with st.expander("📋 Copy text"):
            st.code(st.session_state["edited_text"], language=None)  # code blocks have a copy button
