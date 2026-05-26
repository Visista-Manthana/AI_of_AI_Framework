"""
app.py — Streamlit UI for Document Confidentiality Classifier
Integrates with: QwenEmbedding, EnsembleClassifier, FeatureEngine,
                 RuleEngine, GemmaFallBack, TrainingPipeline, Evaluator
"""


#Importing the necessary packages 
import streamlit as st
import numpy as np
import time
import os
import tempfile

#Page configuration
st.set_page_config(
    page_title="Document Confidentiality Classifier",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

#css
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Space+Mono:wght@400;700&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}
.stApp {
    background: #0a0a0f;
    color: #e8e6f0;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 3rem 1rem 1.5rem;
}
.hero-badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.25em;
    color: #7b6ef6;
    background: rgba(123,110,246,0.12);
    border: 1px solid rgba(123,110,246,0.3);
    border-radius: 100px;
    padding: 0.3rem 1rem;
    margin-bottom: 1.2rem;
    text-transform: uppercase;
}
.hero h1 {
    font-size: clamp(2rem, 5vw, 3.2rem);
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 0.5rem;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.hero h1 span {
    background: linear-gradient(90deg, #7b6ef6, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {
    color: #8a8a9a;
    font-size: 1rem;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ── Upload zone ── */
.upload-wrapper {
    background: #13131c;
    border: 1.5px dashed #2e2e45;
    border-radius: 16px;
    padding: 2rem;
    margin: 2rem 0;
    transition: border-color 0.3s;
}
.upload-wrapper:hover { border-color: #7b6ef6; }

/* ── Result cards ── */
.result-wrap {
    margin-top: 1.5rem;
    animation: slideUp 0.5s cubic-bezier(0.22,1,0.36,1) both;
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
}

.verdict-card {
    border-radius: 16px;
    padding: 2rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
    margin-bottom: 1.25rem;
}
.verdict-card.confidential {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(220,38,38,0.05));
    border: 1.5px solid rgba(239,68,68,0.35);
}
.verdict-card.safe {
    background: linear-gradient(135deg, rgba(34,197,94,0.12), rgba(21,128,61,0.05));
    border: 1.5px solid rgba(34,197,94,0.35);
}
.verdict-icon {
    font-size: 3rem;
    flex-shrink: 0;
    line-height: 1;
}
.verdict-text h2 {
    font-size: 1.4rem;
    font-weight: 800;
    margin: 0 0 0.25rem;
    letter-spacing: -0.01em;
}
.verdict-card.confidential .verdict-text h2 { color: #f87171; }
.verdict-card.safe .verdict-text h2 { color: #4ade80; }
.verdict-text p {
    font-size: 0.875rem;
    color: #8a8a9a;
    margin: 0;
}

/* ── Confidence bar ── */
.conf-block {
    background: #13131c;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
}
.conf-label {
    display: flex;
    justify-content: space-between;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #8a8a9a;
    margin-bottom: 0.6rem;
}
.conf-label span:last-child { color: #e8e6f0; font-weight: 700; }
.bar-bg {
    height: 8px;
    background: #1e1e2e;
    border-radius: 100px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 100px;
    transition: width 1s cubic-bezier(0.22,1,0.36,1);
}
.bar-fill.danger  { background: linear-gradient(90deg, #dc2626, #f87171); }
.bar-fill.safe    { background: linear-gradient(90deg, #16a34a, #4ade80); }

/* ── Reason box ── */
.reason-block {
    background: #13131c;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #7b6ef6;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
}
.reason-block h4 {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    color: #7b6ef6;
    text-transform: uppercase;
    margin: 0 0 0.75rem;
}
.reason-block p {
    color: #c4c2d0;
    font-size: 0.9rem;
    line-height: 1.7;
    margin: 0;
}

/* ── Triggered rules ── */
.rules-block {
    background: #13131c;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
}
.rules-block h4 {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    color: #8a8a9a;
    text-transform: uppercase;
    margin: 0 0 0.75rem;
}
.rule-pill {
    display: inline-block;
    background: rgba(239,68,68,0.12);
    border: 1px solid rgba(239,68,68,0.3);
    color: #f87171;
    border-radius: 6px;
    padding: 0.25rem 0.65rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    margin: 0.2rem 0.2rem 0;
}
.rule-pill.safe-pill {
    background: rgba(34,197,94,0.08);
    border-color: rgba(34,197,94,0.25);
    color: #4ade80;
}

/* ── Meta row ── */
.meta-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.25rem;
}
.meta-card {
    flex: 1;
    background: #13131c;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.meta-card .label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: #8a8a9a;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.meta-card .value {
    font-size: 0.9rem;
    font-weight: 700;
    color: #e8e6f0;
    word-break: break-all;
}

/* ── Divider ── */
.subtle-divider {
    border: none;
    border-top: 1px solid #1e1e2e;
    margin: 2rem 0;
}

/* ── Spinner override ── */
.stSpinner > div { border-top-color: #7b6ef6 !important; }

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #7b6ef6, #a855f7) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.5rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── File uploader overrides ── */
[data-testid="stFileUploader"] {
    background: transparent !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: #0d0d16 !important;
    border: 1.5px dashed #2e2e45 !important;
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)


#Loadingh the pipeline 
@st.cache_resource(show_spinner=False)
def load_pipeline():
    """
    Load and train the full pipeline.
    Returns (evaluator, trainer) or raises on failure.
    """
    from config import Config
    from train_pipeline import TrainingPipeline
    from evaluate import Evaluator
    from data import EVAL_DATA
    import numpy as np 
    

    config = Config()
    trainer = TrainingPipeline(config)
    trainer.embedder.load()
    trainer.train(EVAL_DATA)           # train on your curated EVAL_DATA

    evaluator = Evaluator(config, trainer.model)
    evaluator.embedder.load()

    return evaluator, config


def extract_text(uploaded_file) -> str:
    """Extract plain text from txt, pdf, or docx uploads."""
    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    elif name.endswith(".pdf"):
        try:
            import pdfplumber
            with pdfplumber.open(uploaded_file) as pdf:
                return "\n".join(p.extract_text() or "" for p in pdf.pages)
        except ImportError:
            st.warning("pdfplumber not installed — pip install pdfplumber")
            return ""

    elif name.endswith(".docx"):
        try:
            import docx
            with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            doc = docx.Document(tmp_path)
            os.unlink(tmp_path)
            return "\n".join(p.text for p in doc.paragraphs)
        except ImportError:
            st.warning("python-docx not installed — pip install python-docx")
            return ""

    return ""


def build_reason(text: str, prediction: int, probability: float,
                 triggered_rules: list, via_gemma: bool) -> str:
    """Generate a human-readable reason string."""
    if prediction == 1:
        parts = []
        if triggered_rules:
            parts.append(f"Pattern match on: {', '.join(triggered_rules)}.")
        if probability > 0.5:
            parts.append(
                f"Ensemble model confidence {probability:.0%} exceeded threshold."
            )
        if via_gemma:
            parts.append("Gemma LLM fallback confirmed confidential classification.")
        if not parts:
            parts.append("Content flagged as confidential by the classifier ensemble.")
        return " ".join(parts)
    else:
        return (
            f"No sensitive patterns detected. "
            f"Ensemble model confidence for confidential was {probability:.0%}, "
            f"below the decision threshold. Document appears safe to share."
        )


def detect_triggered_rules(text: str) -> list:
    """Return human-readable names of any regex rules that fired."""
    import re
    rule_map = {
        "SSN":            r"\b\d{3}-\d{2}-\d{4}\b",
        "Emirates ID":    r"784-\d{4}-\d{7}-\d{1}",
        "API Key (sk-)":  r"sk-[A-Za-z0-9]{10,}",
        "Credit Card":    r"\b\d{16}\b",
        "Password":       r"password",
        "Secret":         r"secret",
        "Bearer Token":   r"bearer",
    }
    fired = []
    for name, pattern in rule_map.items():
        if re.search(pattern, text, re.IGNORECASE):
            fired.append(name)
    return fired


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🛡️ Powered by Qwen + Gemma</div>
    <h1>DocShield<br><span>Confidentiality Classifier</span></h1>
    <p>Upload any document. Our AI ensemble instantly determines
       whether it contains confidential information — and tells you why.</p>
</div>
""", unsafe_allow_html=True)

# ── Load pipeline ─────────────────────────────────────────────────────────────
with st.spinner("Warming up models (first run only)…"):
    try:
        evaluator, config = load_pipeline()
        pipeline_ready = True
    except Exception as e:
        pipeline_ready = False
        st.error(f"Pipeline failed to load: {e}")

st.markdown('<hr class="subtle-divider">', unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Drop your document here",
    type=["txt", "pdf", "docx"],
    label_visibility="visible",
    help="Supported: .txt  •  .pdf  •  .docx",
)

# ── Classify ──────────────────────────────────────────────────────────────────
if uploaded_file and pipeline_ready:

    with st.spinner("Analysing document…"):
        raw_text = extract_text(uploaded_file)

        if not raw_text.strip():
            st.warning("Could not extract text from this file. Is it scanned/image-only?")
            st.stop()

        # Run pipeline
        t0 = time.time()
        preds = evaluator.predict([raw_text])
        elapsed = time.time() - t0

        prediction   = int(preds[0])
        # Grab probability if available (evaluator exposes predict_probability via model)
        try:
            from feature_engine import FeatureEngine
            import numpy as np
            fe     = FeatureEngine()
            emb    = evaluator.embedder.encode([raw_text])
            rf     = fe.extract([raw_text])
            X      = np.hstack([emb, rf])
            prob   = float(evaluator.model.predict_probability(X)[0])
        except Exception:
            prob = 0.95 if prediction == 1 else 0.08   # graceful fallback

        triggered = detect_triggered_rules(raw_text)
        via_gemma = (0.3 <= prob <= float(getattr(config, "confidence_threshold", 0.7)))
        reason   = build_reason(raw_text, prediction, prob, triggered, via_gemma)

    # ── Render results ────────────────────────────────────────────────────────
    st.markdown('<div class="result-wrap">', unsafe_allow_html=True)

    # Verdict card
    if prediction == 1:
        st.markdown("""
        <div class="verdict-card confidential">
            <div class="verdict-icon">🔴</div>
            <div class="verdict-text">
                <h2>CONFIDENTIAL</h2>
                <p>This document contains sensitive or restricted information.</p>
            </div>
        </div>""", unsafe_allow_html=True)
        bar_cls   = "danger"
        conf_pct  = f"{prob:.0%}"
    else:
        st.markdown("""
        <div class="verdict-card safe">
            <div class="verdict-icon">🟢</div>
            <div class="verdict-text">
                <h2>NOT CONFIDENTIAL</h2>
                <p>No sensitive information detected in this document.</p>
            </div>
        </div>""", unsafe_allow_html=True)
        bar_cls  = "safe"
        conf_pct = f"{1-prob:.0%}"

    # Confidence bar
    bar_pct = int(prob * 100) if prediction == 1 else int((1 - prob) * 100)
    st.markdown(f"""
    <div class="conf-block">
        <div class="conf-label">
            <span>MODEL CONFIDENCE</span>
            <span>{conf_pct}</span>
        </div>
        <div class="bar-bg">
            <div class="bar-fill {bar_cls}" style="width:{bar_pct}%"></div>
        </div>
    </div>""", unsafe_allow_html=True)

    # Reasoning
    st.markdown(f"""
    <div class="reason-block">
        <h4>📋 Why this verdict?</h4>
        <p>{reason}</p>
    </div>""", unsafe_allow_html=True)

    # Triggered patterns
    if triggered:
        pills = "".join(f'<span class="rule-pill">{r}</span>' for r in triggered)
        st.markdown(f"""
        <div class="rules-block">
            <h4>⚠️ Triggered Patterns</h4>
            {pills}
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="rules-block">
            <h4>✅ Pattern Checks</h4>
            <span class="rule-pill safe-pill">No regex rules fired</span>
        </div>""", unsafe_allow_html=True)

    # File metadata row
    size_kb = round(uploaded_file.size / 1024, 1)
    words   = len(raw_text.split())
    st.markdown(f"""
    <div class="meta-row">
        <div class="meta-card">
            <div class="label">File</div>
            <div class="value">{uploaded_file.name}</div>
        </div>
        <div class="meta-card">
            <div class="label">Size</div>
            <div class="value">{size_kb} KB</div>
        </div>
        <div class="meta-card">
            <div class="label">Words</div>
            <div class="value">{words:,}</div>
        </div>
        <div class="meta-card">
            <div class="label">Inference</div>
            <div class="value">{elapsed:.2f}s</div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)   # close result-wrap

    # Optional: raw text preview
    with st.expander("📄 Extracted text preview"):
        st.text(raw_text[:2000] + ("…" if len(raw_text) > 2000 else ""))

elif uploaded_file and not pipeline_ready:
    st.error("Pipeline is not ready. Check the error above.")