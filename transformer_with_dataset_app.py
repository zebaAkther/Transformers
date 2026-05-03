# =====================================
# IMPORT LIBRARIES
# =====================================
import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# =====================================
# LOAD MODEL
# =====================================
@st.cache_resource
def load_model():
    model = BertForSequenceClassification.from_pretrained("sentiment_model")
    tokenizer = BertTokenizer.from_pretrained("sentiment_model")
    return model, tokenizer

model, tokenizer = load_model()
model.eval()

# =====================================
# PREDICTION FUNCTION (FIXED)
# =====================================
def predict_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    # 🔥 Apply softmax for better prediction
    probs = torch.nn.functional.softmax(logits, dim=1)

    negative_score = probs[0][0].item()
    positive_score = probs[0][1].item()

    if positive_score > negative_score:
        return f"Positive 😊 ({round(positive_score*100,2)}%)"
    else:
        return f"Negative 😞 ({round(negative_score*100,2)}%)"

# =====================================
# UI
# =====================================
st.set_page_config(page_title="E-Commerce Sentiment Analysis", layout="centered")

st.title("🛍️ E-Commerce Sentiment Analysis (BERT)")
st.write("Analyze product reviews using your trained model")

user_input = st.text_area("Enter Review")

if st.button("Analyze"):
    if user_input.strip():
        result = predict_sentiment(user_input)
        st.success(f"Sentiment: {result}")
    else:
        st.warning("Please enter some text")