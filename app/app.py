import re
from pathlib import Path

import joblib
import streamlit as st
from scipy.sparse import hstack

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

MODEL_PATH = PROJECT_DIR / "Models" / "sms_spam_model.joblib"

CONTRACTION_PATTERNS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"),
    (r"\bcannot\b", "can not"), (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"), (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"), (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"), (r"\bweren't\b", "were not"),
    (r"\bwouldn't\b", "would not"), (r"\bshouldn't\b", "should not"),
    (r"\bcouldn't\b", "could not"), (r"\bmustn't\b", "must not"),
]

def preprocess_sms(message):
    text = str(message).lower()
    for pattern, replacement in CONTRACTION_PATTERNS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", text)
    text = re.sub(r"[$£€]", " currencytoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    text = re.sub(r"[^a-z_\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH}. Run the notebook through its model-saving cell first."
        )
    return joblib.load(MODEL_PATH)

def predict(message, artifact):
    processed = preprocess_sms(message)
    name = artifact["model_name"]

    if name == "BoW + Naive Bayes":
        X = artifact["bow_vectorizer"].transform([processed])
    elif name == "Word + Char TF-IDF + Linear SVM":
        word = artifact["tfidf_vectorizer"].transform([processed])
        char = artifact["char_vectorizer"].transform([processed])
        X = hstack([word, char]).tocsr()
    else:
        X = artifact["tfidf_vectorizer"].transform([processed])

    model = artifact["model"]
    if artifact["score_kind"] == "probability":
        spam_idx = list(model.classes_).index("spam")
        score = float(model.predict_proba(X)[0, spam_idx])
    else:
        score = float(model.decision_function(X)[0])

    label = "SPAM" if score >= artifact["threshold"] else "HAM"
    return label, score, processed

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")
st.title("SMS Spam Detector")
st.write("Enter a message to classify it as spam or ham.")

try:
    artifact = load_artifact()
    st.caption(f"Selected model: {artifact['model_name']}")
    message = st.text_area("SMS message", height=150)
    if st.button("Classify message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            label, score, processed = predict(message, artifact)
            if label == "SPAM":
                st.error("Prediction: SPAM")
            else:
                st.success("Prediction: HAM")
            st.write(f"Model score: `{score:.4f}`")
            with st.expander("View normalized text"):
                st.write(processed)
            st.caption("This is a model prediction, not a guarantee.")
except Exception as exc:
    st.error(str(exc))
