import streamlit as st
from model import predict_next_words, autocomplete_sentence, TONE_PROMPTS
from baseline import TrigramBaseline

st.set_page_config(page_title="ContextShift", layout="wide")

# Complete Custom CSS: No white header bar, Big Bold Gradient Title, Dark Theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* Hide top white Streamlit header bar & remove top gap */
[data-testid="stHeader"] {
    background: transparent !important;
    height: 0px !important;
}
.block-container {
    padding-top: 1.5rem !important;
}

/* Main app background */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
    color: #f8fafc;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Main Title - Big & Bold */
.main-title {
    font-size: 3.2rem !important;
    font-weight: 800 !important;
    line-height: 1.15 !important;
    background: linear-gradient(90deg, #38bdf8, #a855f7, #ec4899) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    margin-bottom: 6px !important;
}

.sub-title {
    font-size: 1.05rem;
    font-weight: 500;
    color: #cbd5e1;
    margin-bottom: 20px;
}

/* Text Area */
textarea {
    background-color: #1e293b !important;
    color: #f8fafc !important;
    border: 2px solid #6366f1 !important;
    border-radius: 12px !important;
    font-family: 'Poppins', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
}

/* Buttons (Prediction Chips & Quick Samples) */
div.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: #ffffff;
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    border: none;
    border-radius: 10px;
    padding: 0.5rem 1rem;
    transition: all 0.2s ease-in-out;
    box-shadow: 0 4px 10px rgba(79, 70, 229, 0.35);
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #06b6d4, #8b5cf6);
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(139, 92, 246, 0.5);
    color: #ffffff;
}

/* Headings & labels */
h2, h3, label, .stMarkdown p {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

/* Card container for Baseline */
.baseline-card {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid #475569;
    border-radius: 12px;
    padding: 15px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-title">ContextShift: Multi-Sentence Next-Word Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Tone- & Context-Aware NLP Predictor • DistilGPT-2 vs Trigram Baseline</p>', unsafe_allow_html=True)

if "text" not in st.session_state:
    st.session_state["text"] = (
        "I applied for the software internship last Monday. "
        "Yesterday, the HR team sent an email asking for my availability. "
        "I am really looking forward to the"
    )

# Sidebar
st.sidebar.header("⚙️ Controls")
tone = st.sidebar.selectbox("Writing Tone / Style", list(TONE_PROMPTS.keys()))
top_k = st.sidebar.slider("Top-K Predictions", 3, 8, 5)
show_compare = st.sidebar.toggle("Compare with Trigram Baseline", value=True)

# Quick samples
st.write("**Quick Sample Paragraphs:**")
c1, c2, c3 = st.columns(3)
if c1.button("📧 Internship Email"):
    st.session_state["text"] = "I applied for the software internship last Monday. Yesterday, the HR team sent an email asking for my availability. I am really looking forward to the"
if c2.button("📚 Research Abstract"):
    st.session_state["text"] = "Deep learning models have transformed natural language processing. However, capturing long-range context across multiple sentences remains a challenge. In this study, we propose"
if c3.button("💬 Casual Chat"):
    st.session_state["text"] = "Hey bro, I just finished setting up the project in VS Code. Everything is working fine now. Do you want to"

# Main text area
user_text = st.text_area("Enter multiple sentences:", value=st.session_state["text"], height=140, key="text_input")
st.session_state["text"] = user_text

def append_word(word):
    sep = "" if st.session_state["text"].endswith((" ", "\n")) else " "
    st.session_state["text"] = st.session_state["text"] + sep + word

if user_text.strip():
    col_main, col_base = st.columns([2, 1] if show_compare else [1, 0.01])

    with col_main:
        st.subheader(f"✨ DistilGPT-2 Predictions ({tone})")
        preds = predict_next_words(user_text, tone=tone, top_k=top_k)

        btn_cols = st.columns(len(preds))
        for i, (word, prob) in enumerate(preds):
            if btn_cols[i].button(f"{word} ({prob}%)", key=f"pred_{i}_{word}"):
                append_word(word)
                st.rerun()

        st.write("")
        for word, prob in preds:
            st.progress(min(prob / 100.0, 1.0), text=f"**{word}** — {prob}%")

        st.write("")
        if st.button("🚀 Complete Sentence", type="primary"):
            with st.spinner("Generating..."):
                rest = autocomplete_sentence(user_text, tone=tone)
                append_word(rest)
                st.rerun()

    if show_compare:
        with col_base:
            st.subheader("📊 Trigram Baseline")
            baseline = TrigramBaseline()
            b_preds = baseline.predict(user_text, top_k=top_k)
            if b_preds:
                html_items = "".join([f"<p style='color:#38bdf8; font-weight:700; margin:6px 0;'>• {w} — <span style='color:#f8fafc;'>{p}%</span></p>" for w, p in b_preds])
                st.markdown(f'<div class="baseline-card">{html_items}</div>', unsafe_allow_html=True)
            else:
                st.info("No match in small Trigram corpus. Notice how DistilGPT-2 still handles context!")