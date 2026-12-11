# ✍️ InkVision AI
Handwriting enhancement & recognition with **OpenCV + TrOCR (microsoft/trocr-base-handwritten)**,
evaluated on **Teklia/IAM-line** with **JiWER** (CER, WER, exact match).

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Python 3.10+ recommended. **First run needs internet**: TrOCR weights (~1.3 GB) and the IAM-line
dataset are downloaded once and cached by Hugging Face (`~/.cache/huggingface`). A GPU is used
automatically if available; CPU works but is slower.

## Pages
| Page | What it does |
|---|---|
| Home | Introduction, objectives, workflow, start button |
| Handwriting Recognition | Upload → image info → choose OpenCV enhancement → side-by-side preview → TrOCR → edit → download TXT |
| Dataset Explorer | Real IAM-line splits/sizes/columns, sample images with ground truth, optional TrOCR run on shown samples |
| Model Evaluation | Runs TrOCR on the *same* test samples under 6 conditions; CER / WER / exact match, bar charts, per-sample table |

## Evaluation conditions
`Original`, `Blurred` (Gaussian 9×9, σ=3), `Noisy` (Gaussian noise σ=25, seeded),
`Enhanced` (selected technique on the original), `Blurred → Enhanced`, `Noisy → Enhanced`.
Samples are drawn from the **test** split with a fixed seed; results are written to
`outputs/evaluation_results.json`. The page shows nothing until a real run has been done.

## Notes & limitations
- TrOCR reads **one line** of text. Upload a cropped line, or tick *Split into lines* for multi-line images (simple projection-based splitter; works best on clean, well-spaced lines).
- Enhancement does not always help: TrOCR is already robust on clean images, and aggressive options such as adaptive thresholding can *hurt* accuracy. The evaluation page measures this rather than assuming it.
- No fine-tuning is performed; the pretrained model is used as-is. No confidence scores are shown (the plain `generate` API doesn't produce a calibrated one).

## Structure
```
app.py                     Home + navigation
pages/                     Recognition, Dataset Explorer, Model Evaluation
utils/preprocessing.py     OpenCV enhancement, degradation, line splitting
utils/recognition.py       Cached TrOCR loading + batched inference
utils/dataset_loader.py    Cached IAM-line loading, column/split detection
utils/evaluation.py        CER/WER/exact match, result saving
utils/ui.py                CSS + cards
outputs/                   evaluation_results.json is written here
```
