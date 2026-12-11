"""Page 4: CER / WER / exact match on real IAM-line test samples."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import dataset_loader as dl
from utils import evaluation as ev
from utils import preprocessing as prep
from utils.recognition import ModelLoadError
from utils.ui import metric_card, page_header

page_header("📊 Model Evaluation", "Real predictions vs. ground truth on the IAM-line test split.")

st.subheader("Run an evaluation")
c1, c2, c3 = st.columns(3)
with c1:
    n_samples = st.slider("Test samples", 10, 200, 30, step=5,
                          help="Same samples are used for every condition. More samples = slower on CPU.")
with c2:
    technique = st.selectbox("Enhancement used for 'Enhanced'", prep.TECHNIQUES[1:], index=len(prep.TECHNIQUES) - 2)
with c3:
    st.write("")
    run = st.button("▶️ Run evaluation", type="primary")
st.caption("Each sample is recognized under 6 conditions, so 30 samples = 180 TrOCR inferences "
           "(a few minutes on CPU). Results are saved to `outputs/evaluation_results.json`.")

if run:
    try:
        ds = dl.load_iam_dataset()
        image_col, text_col = dl.detect_columns(ds)
        split_name = dl.find_split(ds, "test")
        if split_name is None:
            raise ValueError(f"No 'test' split found. Available splits: {list(ds)}")
        bar, status = st.progress(0.0), st.empty()
        ev.run_evaluation(
            ds[split_name], image_col, text_col, split_name, n_samples, technique,
            progress_callback=lambda f, msg: (bar.progress(min(f, 1.0)), status.write(msg)),
        )
        bar.empty(); status.empty()
        st.success("Evaluation finished.")
    except ModelLoadError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Evaluation failed: {exc}")

results = ev.load_results()
if results is None:
    st.info("No evaluation has been run yet. Click **Run evaluation** - nothing is shown until real results exist.")
    st.stop()

meta, metrics = results["meta"], results["metrics"]
st.divider()
m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("Evaluated samples", str(meta["num_samples"]), f"{meta['split']} split, seed {meta['seed']}")
with m2:
    metric_card("Original CER", f"{metrics['Original']['CER']*100:.2f}%", "lower is better")
with m3:
    metric_card("Original WER", f"{metrics['Original']['WER']*100:.2f}%", "lower is better")
with m4:
    metric_card("Original exact match", f"{metrics['Original']['Exact Match']*100:.2f}%", "higher is better")

df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Condition"})
for col in ["CER", "WER", "Exact Match"]:
    df[col] = df[col] * 100  # percent

st.write("")
st.caption(f"Model: `{meta['model']}` · Enhancement: **{meta['enhancement']}** · Run: {meta['timestamp']}")
st.dataframe(df.style.format({"CER": "{:.2f}%", "WER": "{:.2f}%", "Exact Match": "{:.2f}%"}),
             use_container_width=True, hide_index=True)

colors = ["#2563EB", "#7C3AED", "#8B5CF6", "#3B82F6", "#6366F1", "#A78BFA"]
for col, (metric, better) in zip(st.columns(3), [("CER", "lower"), ("WER", "lower"), ("Exact Match", "higher")]):
    with col:
        fig = px.bar(df, x="Condition", y=metric, color="Condition", color_discrete_sequence=colors,
                     title=f"{metric} (%) - {better} is better", text=df[metric].round(1))
        fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                          margin=dict(l=10, r=10, t=50, b=10), xaxis_title=None, yaxis_title="%")
        fig.update_xaxes(tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

with st.expander("Per-sample predictions"):
    s = results["samples"]
    table = {"Index": s["index"], "Ground truth": s["reference"]}
    table.update({f"{c}": s["predictions"][c] for c in ev.CONDITIONS})
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
