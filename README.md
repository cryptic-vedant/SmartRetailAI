# Smart Retail AI

An AI-powered Retail Analytics System built using **FastAPI, OpenCV, TensorFlow, Machine Learning, and NLP**. The project provides multiple intelligent services for modern retail businesses, including product classification, customer face recognition, sentiment analysis, and an FAQ chatbot.

---

# Features

### Product Classification
- Image-based product recognition
- Built using TensorFlow and MobileNetV2
- Predicts product category from uploaded images

---

### Face Recognition
- Detects faces using OpenCV Haar Cascade
- Recognizes registered customers using the LBPH Face Recognizer
- Useful for customer identification and personalized services

---

### Sentiment Analysis
- Analyzes customer reviews
- Predicts:
  - Positive
  - Negative
  - Neutral
- Built using TF-IDF and Logistic Regression

---

### AI Chatbot
- Answers common customer queries
- Supports FAQs such as:
  - Store timings
  - Return policy
  - Order status
  - Payment methods
- Built using TF-IDF + Logistic Regression

---

# 🛠️ Tech Stack

## Backend
- FastAPI
- Python 3.11
- Uvicorn

## Machine Learning
- TensorFlow / Keras
- Scikit-learn
- Joblib

## Computer Vision
- OpenCV
- Haar Cascade
- LBPH Face Recognizer

## NLP
- NLTK
- spaCy
- TF-IDF Vectorizer
- Logistic Regression

## Other Libraries
- NumPy
- Pandas
- Pillow
- Matplotlib

---

# 📂 Project Structure

```
SmartRetailAI
│
├── app
│   ├── data
│   │   ├── known_faces
│   │   ├── sentiment
│   │   └── intents.json
│   │
│   ├── models
│   │   ├── chatbot
│   │   ├── lbph
│   │   ├── sentiment
│   │   └── product_classifier.keras
│   │
│   ├── routers
│   │   ├── product_router.py
│   │   ├── face_router.py
│   │   ├── sentiment_router.py
│   │   └── chat_router.py
│   │
│   ├── services
│   │   ├── product_service.py
│   │   ├── face_service.py
│   │   ├── sentiment_service.py
│   │   ├── chat_service.py
│   │   └── cv_utils.py
│   │
│   ├── training
│   │   ├── train_product_classifier.py
│   │   ├── train_face_recognizer.py
│   │   ├── train_sentiment_model.py
│   │   └── train_chatbot.py
│   │
│   ├── main.py
│   └── schemas.py
│
├── data
│   ├── fashion_mnist
│   └── haarcascades
│
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

---

# Installation

## Clone Repository

```bash
git clone <repository-url>

cd SmartRetailAI
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the API

```bash
cd app

uvicorn main:app --reload
```

Server starts at:

```
http://127.0.0.1:8000
```

Swagger Documentation:

```
http://127.0.0.1:8000/docs
```

---

# API Endpoints

| Method | Endpoint | Description |
|----------|--------------------------|-------------------------|
| POST | /product/predict | Product Classification |
| POST | /face/recognize | Face Recognition |
| POST | /sentiment/predict | Sentiment Analysis |
| POST | /chat/ask | Retail FAQ Chatbot |

---

# Machine Learning Models

## Product Classification

- Model: MobileNetV2 (Transfer Learning)
- Framework: TensorFlow/Keras
- Dataset: Fashion-MNIST

---

## Face Recognition

- Face Detection:
  - Haar Cascade

- Face Recognition:
  - LBPH Face Recognizer

---

## Sentiment Analysis

- TF-IDF Vectorizer
- Logistic Regression

Outputs:

- Positive
- Neutral
- Negative

---

## Chatbot

- TF-IDF
- Logistic Regression
- Intent Classification

Supported Intents:

- Greeting
- Store Hours
- Return Policy
- Payment
- Order Status
- Goodbye

---

# Screenshots

## Swagger API

![Swagger](screenshots/swagger_ui.png)

---

## Product Classification

![Product](screenshots/product_classification.png)

---

## Face Recognition

![Face](screenshots/face_recognition.png)

---

## Sentiment Analysis

![Sentiment](screenshots/sentiment_analysis.png)

---

## Chatbot

![Chatbot](screenshots/faq_chatbot.png)

---

# Future Improvements

- Real-time webcam face recognition
- Deep learning-based face recognition (FaceNet / ArcFace)
- DistilBERT-based sentiment analysis
- Voice-enabled chatbot
- Customer recommendation engine
- Inventory forecasting
- Database integration
- User authentication
- Cloud deployment

---

# Developed By

**Vedant Tule**

Artificial Intelligence & Machine Learning Student

---

# License

This project is developed for educational and academic purposes.