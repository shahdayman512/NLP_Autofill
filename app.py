"""
Run with:  streamlit run app.py
"""

import os
import pandas as pd
from collections import Counter
import streamlit as st
from data_loader import get_clean_corpus
from nlp_model import NGramAutofill

st.set_page_config(
    page_title="NLP Autofill ",
    page_icon="🌸",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #fff0f5 0%, #fce4ec 40%, #fdf2f8 100%);
    min-height: 100vh;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; max-width: 760px; }

.hero {
    background: linear-gradient(135deg, #e91e8c 0%, #f06292 50%, #f48fb1 100%);
    border-radius: 24px;
    padding: 2.5rem 2rem 2rem;
    text-align: center;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(233,30,140,0.25);
}
.hero::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 180px; height: 180px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
}
.hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: white;
    margin: 0 0 0.4rem;
    position: relative; z-index: 1;
}
.hero p {
    color: rgba(255,255,255,0.88);
    font-size: 0.92rem;
    margin: 0;
    font-weight: 300;
    position: relative; z-index: 1;
}

.stats-row {
    display: flex;
    gap: 10px;
    justify-content: center;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
}
.stat-card {
    background: white;
    border: 1.5px solid #fce4ec;
    border-radius: 14px;
    padding: 10px 20px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(233,30,140,0.08);
    min-width: 120px;
}
.stat-card .num {
    font-size: 1.3rem;
    font-weight: 600;
    color: #e91e8c;
    display: block;
    line-height: 1.1;
}
.stat-card .lbl {
    font-size: 0.72rem;
    color: #ad6d80;
    font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.3px;
}

.sec-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #c2185b;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

div[data-testid="stTextInput"] input {
    border: 2px solid #f8bbd0 !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    font-size: 1rem !important;
    background: white !important;
    color: #4a1942 !important;
    box-shadow: 0 4px 20px rgba(233,30,140,0.08) !important;
    transition: border-color .2s, box-shadow .2s !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #e91e8c !important;
    box-shadow: 0 0 0 4px rgba(233,30,140,0.12) !important;
}
div[data-testid="stTextInput"] input::placeholder { color: #e8a4b8 !important; }

div[data-testid="stButton"] > button {
    border-radius: 12px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    transition: all .2s !important;
    border: 1.5px solid #f8bbd0 !important;
    background: white !important;
    color: #c2185b !important;
}
div[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #e91e8c, #f06292) !important;
    color: white !important;
    border-color: transparent !important;
    box-shadow: 0 6px 20px rgba(233,30,140,0.3) !important;
    transform: translateY(-1px) !important;
}

.pills-wrap {
    background: white;
    border: 1.5px solid #fce4ec;
    border-radius: 18px;
    padding: 14px 16px;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 20px rgba(233,30,140,0.07);
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    min-height: 56px;
    align-items: center;
}
.pill {
    background: linear-gradient(135deg, #fce4ec, #fdf2f8);
    color: #c2185b;
    border: 1.5px solid #f8bbd0;
    border-radius: 50px;
    padding: 6px 16px;
    font-size: 0.88rem;
    font-weight: 500;
    display: inline-block;
}
.pill-empty { color: #e8a4b8; font-size: 0.88rem; font-style: italic; }

.auto-box {
    background: white;
    border-radius: 18px;
    border: 1.5px solid #fce4ec;
    padding: 16px 44px 16px 20px;
    font-size: 1.05rem;
    line-height: 1.7;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 20px rgba(233,30,140,0.07);
    position: relative;
}
.auto-box::before {
    content: '';
    position: absolute;
    top: 12px; right: 14px;
    font-size: 1rem;
    opacity: .5;
}
.auto-typed { color: #4a1942; font-weight: 500; }
.auto-added { color: #e91e8c; font-style: italic; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #fdf2f8, #fff0f5) !important;
    border-right: 1.5px solid #fce4ec !important;
}
hr { border-color: #fce4ec !important; }
</style>
""", unsafe_allow_html=True)

#  Hero 
st.markdown("""
<div class="hero">
  <h1>🌸 NLP Autofill</h1>
  <p>Smart word prediction · Bigram &amp; Trigram Language Model · Twitter Customer Support Dataset</p>
</div>
""", unsafe_allow_html=True)

#  Sidebar 
with st.sidebar:
    st.header("🌸 Settings")
    dataset_path = st.text_input("Dataset path", value="twcs.csv")
    max_rows = st.slider("Max training rows", 1_000, 100_000, 20_000, 1_000)
    top_n = st.slider("Suggestions to show", 3, 10, 6)
    autocomplete_words = st.slider("Auto-complete words", 1, 10, 5)
    retrain = st.button(" Retrain Model")
    st.markdown("---")
    st.caption("Trigram → Bigram → Unigram fallback. Model cached to model.pkl.")

#  Model 
MODEL_PATH = "model.pkl"

@st.cache_resource(show_spinner=False)
def load_model(path, rows, _retrain):
    if _retrain and os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    if os.path.exists(MODEL_PATH) and not _retrain:
        return NGramAutofill.load(MODEL_PATH), None
    if not os.path.exists(path):
        return None, f"Dataset not found at **{path}**."
    with st.spinner("🌸 Loading & cleaning dataset…"):
        corpus = get_clean_corpus(filepath=path, max_rows=rows)
    with st.spinner(f" Training on {len(corpus):,} tweets…"):
        m = NGramAutofill()
        m.train(corpus)
        m.save(MODEL_PATH)
    return m, None

model, error_msg = load_model(dataset_path, max_rows, retrain)

if error_msg:
    st.warning(error_msg)
    demo_corpus = [
        "i need help with my order", "i need to cancel my subscription please",
        "i need a refund for my purchase", "can you help me track my package",
        "can you help me reset my password", "my account is not working properly today",
        "my account was charged twice this month", "please help me with this issue",
        "please contact customer support team", "thank you for your help today",
        "i want to speak to an agent", "i want to know the status of my order",
        "when will my package arrive at home", "why is my account blocked from login",
    ] * 30
    model = NGramAutofill()
    model.train(demo_corpus)

#  Stats 
if model and model.trained:
    st.markdown(f"""
    <div class="stats-row">
      <div class="stat-card"><span class="num">{len(model.vocab):,}</span><span class="lbl">Vocabulary</span></div>
      <div class="stat-card"><span class="num">{len(model.bigram_counts):,}</span><span class="lbl">Bigram Keys</span></div>
      <div class="stat-card"><span class="num">{len(model.trigram_counts):,}</span><span class="lbl">Trigram Keys</span></div>
    </div>""", unsafe_allow_html=True)

#  Session state init 
if "input_value" not in st.session_state:
    st.session_state["input_value"] = ""

def clear_cb():
    st.session_state["input_value"] = ""

def append_word_cb(word, current):
    tokens = current.strip().split()
    if current.endswith(" "):
        st.session_state["input_value"] = current.rstrip() + " " + word + " "
    else:
        st.session_state["input_value"] = " ".join(tokens[:-1] + [word]) + " "

def set_example_cb(ex):
    st.session_state["input_value"] = ex

#  Input 
st.markdown('<div class="sec-label"> Start Typing</div>', unsafe_allow_html=True)
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input(
        "input",
        placeholder="e.g.  i need help with my ...",
        label_visibility="collapsed",
        key="input_value",         
    )
with col2:
    st.button("Clear", use_container_width=True, on_click=clear_cb)

#  Predictions 
if user_input and model:
    mid_word = not user_input.endswith(" ")
    tokens_typed = user_input.strip().split()
    prefix = tokens_typed[-1] if mid_word and tokens_typed else ""
    context = " ".join(tokens_typed[:-1]) if mid_word else user_input.strip()

    suggestions = model.predict(context if mid_word else user_input,
                                top_n=top_n, prefix_filter=prefix)

    #  Word Suggestions 
    st.markdown('<div class="sec-label"> Word Suggestions</div>', unsafe_allow_html=True)
    if suggestions:
        pills_html = "".join(f'<span class="pill">🌸 {w}</span>' for w in suggestions)
        st.markdown(f'<div class="pills-wrap">{pills_html}</div>', unsafe_allow_html=True)
        st.markdown("<small style='color:#ad6d80'>Click to append ↓</small>", unsafe_allow_html=True)
        btn_cols = st.columns(min(len(suggestions), 4))
        for i, word in enumerate(suggestions[:4]):
            with btn_cols[i % 4]:
                st.button(
                    f"+ {word}", key=f"pill_{i}",
                    use_container_width=True,
                    on_click=append_word_cb,
                    args=(word, user_input),
                )
    else:
        st.markdown(
            '<div class="pills-wrap"><span class="pill-empty">No suggestions found yet…</span></div>',
            unsafe_allow_html=True,
        )

    #  Auto-Complete 
    st.markdown('<div class="sec-label"> Auto-Complete</div>', unsafe_allow_html=True)
    completed = model.predict_next_words(user_input.strip(), num_words=autocomplete_words)
    added_part = completed[len(user_input.strip()):]
    st.markdown(
        f'<div class="auto-box">'
        f'<span class="auto-typed">{user_input.strip()}</span>'
        f'<span class="auto-added">{added_part}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if st.button(" Copy completed text"):
        st.code(completed, language=None)

    #  Prediction Confidence Plot 
    if suggestions:
        st.markdown('<div class="sec-label"> Prediction Confidence</div>', unsafe_allow_html=True)
        tokens = user_input.strip().split()
        ctr: Counter = Counter()
        if len(tokens) >= 2:
            ctr = model.trigram_counts.get((tokens[-2], tokens[-1]), Counter())
        if not ctr and tokens:
            ctr = model.bigram_counts.get(tokens[-1], Counter())
        if ctr:
            import plotly.graph_objects as go
            top_words = ctr.most_common(top_n)
            words  = [w for w, _ in top_words]
            counts = [c for _, c in top_words]
            fig = go.Figure(go.Bar(
                x=words, y=counts,
                marker_color="#e91e8c",
                marker_line_color="#c2185b",
                marker_line_width=1.2,
            ))
            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font=dict(family="DM Sans, sans-serif", color="#4a1942"),
                margin=dict(t=10, b=10, l=10, r=10),
                height=260,
                xaxis=dict(
                    showgrid=False,
                    tickfont=dict(size=13, color="#4a1942"),
                    tickcolor="#4a1942",
                    linecolor="#e0e0e0",
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="#fce4ec",
                    tickfont=dict(size=12, color="#4a1942"),
                    tickcolor="#4a1942",
                    linecolor="#e0e0e0",
                ),
            )
            st.plotly_chart(fig, use_container_width=True)

#  Demo Examples 
st.markdown("---")
st.markdown('<div class="sec-label"> Quick Demo Examples</div>', unsafe_allow_html=True)
examples = ["i need help", "can you", "my account", "please help", "i want to"]
ex_cols = st.columns(len(examples))
for i, ex in enumerate(examples):
    with ex_cols[i]:
        st.button(
            ex, key=f"ex_{i}",
            use_container_width=True,
            on_click=set_example_cb,
            args=(ex,),
        )

#  Footer 
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#e8a4b8;font-size:0.82rem;'>"
    "🌸 NLP Autofill · Python · Streamlit · N-gram Models · Kaggle Dataset</p>",
    unsafe_allow_html=True,
)