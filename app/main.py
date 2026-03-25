from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import os
import numpy as np

from .predict_schema import QueryRequest, IntentPrediction
from .responses import get_response_for_intent

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "intent_classifier.pkl")

app = FastAPI(
    title="Customer Support Intent Chatbot API",
    version="1.0.0",
    description="Classify customer queries into intents and return template responses."
)

# Basic CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
@app.on_event("startup")
def load_model():
    global vectorizer, classifier, intent_labels
    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    # classifier.classes_ gives label order used by predict_proba
    intent_labels = classifier.classes_

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict_intent", response_model=IntentPrediction)
def predict_intent(payload: QueryRequest):
    text = payload.query.strip()
    if not text:
        return IntentPrediction(
            intent="unknown",
            confidence=0.0,
            response="Please enter a non-empty query."
        )

    X_vec = vectorizer.transform([text])
    # Get probabilities for each class
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(X_vec)[0]
        best_idx = int(np.argmax(probs))
        best_intent = intent_labels[best_idx]
        best_confidence = float(probs[best_idx])
    else:
        # Fallback: no predict_proba (e.g., LinearSVC)
        best_intent = classifier.predict(X_vec)[0]
        best_confidence = 1.0  # unknown confidence

    response_text = get_response_for_intent(best_intent, best_confidence)

    return IntentPrediction(
        intent=best_intent,
        confidence=best_confidence,
        response=response_text
    )
