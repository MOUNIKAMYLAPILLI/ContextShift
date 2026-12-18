# ContextShift: Multi-Sentence Next-Word Predictor

ContextShift is a tone- and context-aware NLP mini-project that predicts the next word and completes full sentences across **multiple sentences**. It uses a lightweight Transformer (**DistilGPT-2**) conditioned on writing style, alongside a side-by-side **Trigram baseline** comparison.

---

## Features

- **Multi-Sentence Context Awareness** — Tracks context across multiple sentences using Hugging Face `distilgpt2`.
- **Real-Time Tone Steering** — Dynamically adapts predictions for *General*, *Formal Email*, *Academic Essay*, *Casual Chat*, and *Technical Doc*.
- **Interactive Prediction Chips** — Click any Top-K suggested word button (with confidence %) to append it and generate the next prediction instantly.
- **One-Click Sentence Autocomplete** — Completes the rest of the current sentence cleanly at punctuation boundaries.
- **Baseline Comparison** — Side-by-side toggle comparing DistilGPT-2 against a classical Trigram (3-gram) baseline.
- **Custom Dark-Theme UI** — Styled Streamlit interface with Poppins font, gradient buttons, and confidence progress bars.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python |
| **NLP / Deep Learning** | PyTorch, Hugging Face `transformers` (`distilgpt2`) |
| **Baseline Model** | Trigram N-gram (`collections.defaultdict`, `Counter`) |
| **Frontend UI** | Streamlit (Custom CSS) |

---

## Project Structure

ContextShift/
- app.py — Streamlit web interface & custom styling
- model.py — DistilGPT-2 prediction & sentence autocomplete engine
- baseline.py — Trigram N-gram baseline model
- requirements.txt — Python dependencies

---

## How to Run Locally

1. Clone the repository:
   git clone https://github.com/MOUNIKAMYLAPILLI/ContextShift.git
   cd ContextShift

2. Install dependencies:
   pip install -r requirements.txt

3. Run the Streamlit app:
   streamlit run app.py

Open `http://localhost:8501` in your browser. *(On the first run, `distilgpt2` downloads automatically.)*

---

## Live Deployment

Deploy directly on [Streamlit Community Cloud](https://share.streamlit.io/) by selecting:
- **Repository:** `MOUNIKAMYLAPILLI/ContextShift`
- **Branch:** `main`
- **Main file path:** `app.py`## Demo Video
[Watch ContextShift Demo Video]
https://drive.google.com/file/d/12U5K_irybIokkGMLaOR28EYppBufi1jq/view?usp=drivesdk

