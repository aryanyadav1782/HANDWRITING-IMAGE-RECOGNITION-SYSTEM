"""Shared styling and small UI components (light theme, blue/violet accents)."""
import streamlit as st

CSS = """
<style>
:root { --blue:#2563EB; --violet:#7C3AED; --grey:#F3F4F8; --border:#E5E7EB; }
.stApp { background:#FFFFFF; }
section[data-testid="stSidebar"] { background:#F3F4F8; border-right:1px solid var(--border); }
.block-container { padding-top:2rem; max-width:1200px; }
.hero { background:linear-gradient(120deg,#2563EB 0%,#7C3AED 100%); color:#fff;
        padding:1.6rem 2rem; border-radius:16px; margin-bottom:1.2rem; }
.hero h1 { color:#fff; margin:0; font-size:2rem; }
.hero p  { color:#EEF2FF; margin:.4rem 0 0 0; font-size:1.02rem; }
.card { background:#F8F9FC; border:1px solid var(--border); border-radius:14px;
        padding:1rem 1.2rem; height:100%; }
.card .label { color:#6B7280; font-size:.8rem; text-transform:uppercase; letter-spacing:.04em; }
.card .value { color:#4F46E5; font-size:1.6rem; font-weight:700; margin-top:.15rem; }
.card .cap   { color:#6B7280; font-size:.82rem; margin-top:.2rem; }
.card h4 { margin:0 0 .4rem 0; color:#1F2937; }
.card p  { margin:0; color:#4B5563; font-size:.93rem; }
.stButton>button[kind="primary"], .stDownloadButton>button {
    background:linear-gradient(120deg,#2563EB,#7C3AED); color:#fff; border:none; border-radius:10px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; font-weight:600; }
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, caption: str = "") -> None:
    st.markdown(
        f'<div class="card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="cap">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def show_image(img, **kwargs) -> None:
    """st.image that fills its column on both old and new Streamlit versions."""
    try:
        st.image(img, use_container_width=True, **kwargs)
    except TypeError:  # Streamlit < 1.40
        st.image(img, use_column_width=True, **kwargs)
