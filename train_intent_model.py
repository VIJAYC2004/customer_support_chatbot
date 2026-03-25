import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
import joblib
import os

DATA_PATH = "data/customer_support_intents.csv"
MODEL_DIR = "models"
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "intent_classifier.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(path: str):
    df = pd.read_csv(path)
    # Ensure expected columns
    if "text" not in df.columns or "intent" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'intent' columns.")
    df = df.dropna(subset=["text", "intent"])
    return df

def train_model():
    df = load_data(DATA_PATH)
    X = df["text"].astype(str)
    y = df["intent"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF + Logistic Regression pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=20000
        )),
        ("clf", LogisticRegression(
            max_iter=200,
            n_jobs=-1,
            multi_class="auto"
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    # Save components separately (optional but clearer)
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    joblib.dump(tfidf, VECTORIZER_PATH)
    joblib.dump(clf, CLASSIFIER_PATH)
    print(f"Saved vectorizer to {VECTORIZER_PATH}")
    print(f"Saved classifier to {CLASSIFIER_PATH}")

if __name__ == "__main__":
    train_model()
