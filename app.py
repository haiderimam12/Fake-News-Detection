import streamlit as st
import pickle
import re
import os

# ── page config ──────────────────────────────────────────────────
st.set_page_config(page_title="Fake News Detector", page_icon="📰")

st.title("📰 Fake News Detector")
st.write("Paste a news headline or article below and check if it's real or fake.")
st.markdown("---")


# ── helpers ──────────────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@st.cache_resource
def load_model():
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('news_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return tfidf, model


# ── check model files exist ───────────────────────────────────────
if not os.path.exists('tfidf_vectorizer.pkl') or not os.path.exists('news_model.pkl'):
    st.warning("⚠️ Model files not found. Please run the notebook first to train and save the model.")
    st.code("# Run Step 10 in the notebook to generate:\n# tfidf_vectorizer.pkl\n# news_model.pkl")
    st.stop()

tfidf, model = load_model()


# ── input ─────────────────────────────────────────────────────────
news_input = st.text_area("Enter news text here:", height=180,
                           placeholder="e.g. WASHINGTON (Reuters) - The Fed raised interest rates...")

check_btn = st.button("Check News", type="primary")


# ── prediction ────────────────────────────────────────────────────
if check_btn:
    if not news_input.strip():
        st.error("Please enter some text first.")
    else:
        cleaned = clean_text(news_input)
        vec     = tfidf.transform([cleaned])
        pred    = model.predict(vec)[0]
        prob    = model.predict_proba(vec)[0]

        st.markdown("---")

        if pred == 1:
            st.success("✅ This looks like REAL news")
        else:
            st.error("❌ This looks like FAKE news")

        col1, col2 = st.columns(2)
        col1.metric("Fake", f"{prob[0]*100:.1f}%")
        col2.metric("Real", f"{prob[1]*100:.1f}%")

        st.markdown("---")
        with st.expander("See cleaned text"):
            st.write(cleaned)


# ── footer ────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Model: Logistic Regression + TF-IDF  |  Train the model using the notebook first.")
