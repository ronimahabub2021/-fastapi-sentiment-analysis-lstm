# 📄 README.md

# 🚀 Sentiment Analysis API (FastAPI + LSTM)

A 4-class Sentiment Analysis REST API built using Deep Learning (BiLSTM) and FastAPI.

This project classifies text into one of the following sentiments:

- Positive
- Negative
- Neutral
- Irrelevant

---

## 📌 Project Overview

This API uses a trained BiLSTM model built with TensorFlow/Keras.
The model was trained on a labeled sentiment dataset and deployed using FastAPI.

The API accepts raw text input and returns:

- Predicted Sentiment
- Confidence Score

---

## 🏗 Tech Stack

- Python
- TensorFlow / Keras
- FastAPI
- Uvicorn
- Scikit-learn
- Joblib
- NumPy

---

## 📁 Project Structure

```

sentiment-api/
│
├── sentiment_analysis_model.keras
├── tokenizer.joblib
├── encoder.joblib
├── app.py
├── requirements.txt
└── README.md

````

---

## ⚙️ Installation

### 1️⃣ Create Virtual Environment

```bash
python -m venv myenv
````

Activate environment:

Windows:

```bash
myenv\Scripts\activate
```

Mac/Linux:

```bash
source myenv/bin/activate
```

---

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install fastapi uvicorn tensorflow joblib numpy
```

---

## ▶️ Run the API

```bash
uvicorn main:app --reload
```

Server will start at:

```
http://127.0.0.1:8000
```

---

## 📖 API Documentation (Swagger UI)

Open in browser:

```
http://127.0.0.1:8000/docs
```

---

## 🔥 API Endpoints

### 1️⃣ Root Endpoint

```
GET /
```

Response:

```json
{
  "message": "API Running 🚀"
}
```

---

### 2️⃣ Prediction Endpoint

```
POST /predict
```

### Request Body:

```json
{
  "text": "I love this game so much"
}
```

### Response:

```json
{
  "text": "I love this game so much",
  "prediction": "Positive",
  "confidence": 0.94
}
```

---

## 🧠 Model Architecture

* Embedding Layer
* Bidirectional LSTM
* Dropout
* Dense (Softmax – 4 Classes)

Loss Function:

```
sparse_categorical_crossentropy
```

Optimizer:

```
Adam
```

---

## 📦 Saved Files

* `sentiment_analysis_model.keras` → Trained model
* `tokenizer.joblib` → Text tokenizer
* `encoder.joblib` → Label encoder

---

## 🛠 Production Deployment Ideas

* Dockerize the API
* Deploy on AWS EC2
* Deploy on Render / Railway
* Add Authentication
* Add Logging & Monitoring
* Add CI/CD pipeline

---

## 👨‍💻 Author

Roni Mahabub
AI Engineer | Machine Learning Enthusiast

---

## ⭐ Future Improvements

* Replace LSTM with BERT
* Add Batch Prediction
* Add Model Versioning
* Implement MLOps pipeline