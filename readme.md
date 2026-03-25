# Customer Support Intent Chatbot (FastAPI + ML)

An **intent-based customer support chatbot API** that classifies user queries (billing, refund, order status, technical issues, etc.) and returns predefined responses using a trained ML model exposed via **FastAPI**. [web:15][web:109]

---

## 1. Features

- Supervised **intent classification** for customer support queries. [web:109]  
- Baseline **TF–IDF + Logistic Regression** model (scikit‑learn). [web:110][web:115]  
- REST API using **FastAPI** and **Uvicorn**. [web:110][web:112]  
- `/predict_intent` endpoint that returns:
  - Predicted intent
  - Confidence score
  - Response template

---

## 2. Project Structure

```text
customer_support_chatbot/
├─ data/
│  └─ customer_support_intents.csv
├─ models/
│  ├─ tfidf_vectorizer.pkl
│  └─ intent_classifier.pkl
├─ app/
│  ├─ __init__.py
│  ├─ main.py
│  ├─ responses.py
│  └─ predict_schema.py
├─ train_intent_model.py
├─ requirements.txt
└─ README.md
data/ – training data (CSV of queries + intents). [web:22][web:18]

models/ – serialized TF–IDF vectorizer and classifier. [web:110]

app/ – FastAPI application package. [web:63]

train_intent_model.py – script to train and save the model. [web:110]

3. Dataset
This project expects a CSV file at:

text
data/customer_support_intents.csv
The training script works with columns normalized to:

text: customer query

intent: intent label

You can either:

Create a small custom CSV, for example:

text
text,intent
"Where is my order?","order_status"
"I want a refund for my last purchase","refund"
"My payment failed but money was deducted","billing"
"The website is not loading properly","technical_issue"
"How can I track my shipment?","order_status"
"I received a damaged product, please refund","refund"
"Why was I charged twice this month?","billing"
"The app keeps crashing when I log in","technical_issue"
"Can you tell me the status of order #1234?","order_status"
"How do I reset my password?","technical_issue"
Or download a larger customer support intent dataset (e.g., Kaggle “Customer Support Intent Dataset” or Bitext customer support datasets) and map its columns to text and intent inside train_intent_model.py. [web:22][web:87][web:18]

4. Installation
4.1. Clone and enter project
bash
git clone <your-repo-url>.git
cd customer_support_chatbot
4.2. Create virtual environment (recommended)
bash
python -m venv .venv
.\.venv\Scripts\activate         # Windows PowerShell
# source .venv/bin/activate     # Linux/macOS
4.3. Install dependencies
requirements.txt:

text
fastapi
uvicorn
pydantic
pandas
scikit-learn
joblib
numpy
Install:

bash
pip install -r requirements.txt
If you see “Defaulting to user installation because normal site-packages is not writeable”, that is normal on some setups; it just installs to your user site-packages. [web:48][web:51]

5. Training the Intent Model
Make sure data/customer_support_intents.csv exists, then run:

bash
python train_intent_model.py
What this script does (high level): [web:110][web:115]

Loads the CSV.

Maps your dataset columns to text and intent (see the load_data function).

Splits data into train/test (80/20).

Trains a TF–IDF + Logistic Regression pipeline.

Prints a classification report.

Saves:

models/tfidf_vectorizer.pkl

models/intent_classifier.pkl

If you get ValueError: CSV must contain 'text' and 'intent' columns, adjust load_data() to map your actual column names (e.g., query → text, topIntent → intent). [web:93][web:113]

If you ever get EOFError loading the model on app startup, delete the .pkl files and retrain; this happens if saving was interrupted and files are truncated. [web:70][web:74]

6. Running the API
6.1. Ensure package structure
The app directory must be a Python package:

text
app/
  __init__.py
  main.py
  responses.py
  predict_schema.py
An empty __init__.py is enough. [web:63]

6.2. Start the server
From the project root:

bash
python -m uvicorn app.main:app --reload
app.main = module app/main.py

app after : = FastAPI instance defined as app = FastAPI(...) in main.py [web:52][web:63]

If the uvicorn command itself is not recognized, use python -m uvicorn as above or ensure it is installed in your active environment. [web:40][web:52]

Once running, you should see logs like:

text
Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
Application startup complete.
7. API Endpoints
7.1. Root
text
GET /
Optional convenience route (you can add this to main.py):

python
@app.get("/")
def root():
    return {"message": "Customer Support Chatbot API. Visit /docs for Swagger UI."}
If not defined, / returns 404 by default. [web:52]

7.2. Health Check
text
GET /health
Response:

json
{
  "status": "ok"
}
Used to verify the service is up.

7.3. Predict Intent
text
POST /predict_intent
Content-Type: application/json
Request body:

json
{
  "query": "I want a refund for my last purchase"
}
Response body:

json
{
  "intent": "refund",
  "confidence": 0.93,
  "response": "Refunds are usually processed within 5–7 business days once approved. Please provide your order ID and a brief reason so we can start the refund process."
}
The response text comes from a mapping of intents to templates in responses.py. [web:109][web:15]

8. Key Files Overview
8.1. train_intent_model.py
Loads CSV, ensures text and intent columns exist (or maps your columns). [web:93]

Uses TfidfVectorizer + LogisticRegression in a scikit‑learn pipeline. [web:110][web:115]

Saves vectorizer and classifier with joblib.dump. [web:83]

8.2. app/responses.py
Defines high‑level intent → response templates, for example: [web:15][web:109]

order_status

refund

billing

technical_issue

Contains get_response_for_intent(intent, confidence, threshold=0.5) to return either a template or a fallback message when confidence is low or intent is unknown.

8.3. app/predict_schema.py
Pydantic models:

QueryRequest { query: str }

IntentPrediction { intent: str, confidence: float, response: str }

Used for request/response validation in FastAPI. [web:110][web:112]

8.4. app/main.py
Creates app = FastAPI(...). [web:112][web:115]

Loads vectorizer and classifier on startup:

python
@app.on_event("startup")
def load_model():
    global vectorizer, classifier, intent_labels
    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    intent_labels = classifier.classes_
Defines endpoints:

GET /health

POST /predict_intent:

Vectorizes query

Runs classifier

Selects best intent and confidence

Uses get_response_for_intent to generate response

9. Testing
9.1. Swagger UI
Open:

text
http://127.0.0.1:8000/docs
Click POST /predict_intent → “Try it out”.

Example request:

json
{
  "query": "Where is my order?"
}
Expected intent: order_status (with some confidence) and an appropriate response template. [web:109]

9.2. Curl
bash
curl -X POST "http://127.0.0.1:8000/predict_intent" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"The app keeps crashing when I log in\"}"
10. Possible Extensions
To make this project more advanced:

Replace logistic regression with a Transformer‑based classifier (e.g., fine‑tuned BERT) while keeping the same FastAPI interface. [web:108][web:39]

Add multi‑intent classification if you use a dataset annotated with multiple intents per query. [web:20][web:113]

Add logging and analytics: store predictions, intents, and feedback to analyze distribution and performance. [web:109]

Deploy with Docker and a process manager (e.g., Gunicorn + Uvicorn workers) as shown in FastAPI + Docker ML deployment tutorials. [web:112][web:114]

11. Troubleshooting
uvicorn: command not found

Use python -m uvicorn app.main:app --reload or ensure the virtualenv is activated. [web:40][web:52]

ModuleNotFoundError: No module named 'app'

Run from project root and ensure app/__init__.py exists, then use app.main:app. [web:69][web:63]

EOFError when loading model with joblib.load

Delete .pkl files in models/ and rerun python train_intent_model.py. [web:70][web:74]

ValueError: CSV must contain 'text' and 'intent' columns.

Open CSV, check headers, and update load_data() to map your real columns into text and intent. [web:93][web:113]