# ============================================
# 🔹 FastAPI Sentiment Analysis API
# ============================================

from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import joblib
import numpy as np
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ============================================
# 🔹 Load Model, Tokenizer, Encoder
# ============================================

model = tf.keras.models.load_model("sentiment_analysis_model.keras")

# ✅ Direct joblib load (No open() needed)
tokenizer = joblib.load("tokenizer.joblib")
encoder = joblib.load("encoder.joblib")

max_length = 100

# ============================================
# 🔹 Create FastAPI App
# ============================================

app = FastAPI(
    title="Sentiment Analysis API",
    description="4-Class LSTM Sentiment Model API",
    version="1.0"
)

# ============================================
# 🔹 Request Schema
# ============================================

class TextRequest(BaseModel):
    text: str

# ============================================
# 🔹 Text Cleaning Function
# ============================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

# ============================================
# 🔹 Root Endpoint
# ============================================

@app.get("/")
def home():
    return {"message": "Sentiment Analysis API is Running 🚀"}

# ============================================
# 🔹 Prediction Endpoint
# ============================================

@app.post("/predict")
def predict(request: TextRequest):

    cleaned = clean_text(request.text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_length, padding='post')

    probs = model.predict(padded)[0]
    predicted_index = np.argmax(probs)
    predicted_label = encoder.classes_[predicted_index]

    return {
        "text": request.text,
        "prediction": predicted_label,
        "confidence": float(np.max(probs))
    }