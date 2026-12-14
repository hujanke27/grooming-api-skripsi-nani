from pathlib import Path
from typing import List, Union
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

app = FastAPI(title="Grooming Detection API")

vectorizer = joblib.load(ARTIFACTS_DIR / "tfidf_vectorizer.joblib")
model = joblib.load(ARTIFACTS_DIR / "svm_linear_pan12.joblib")

class PredictRequest(BaseModel):
    text: Union[str, List[str]]

@app.get("/")
def home():
    return {"status": "ok", "message": "API Deteksi Grooming Aktif"}

@app.post("/predict")
def predict(payload: PredictRequest):
    texts = [payload.text] if isinstance(payload.text, str) else payload.text
    cleaned = [clean_text(t) for t in texts]
    features = vectorizer.transform(cleaned)
    preds = model.predict(features)

    results = []
    for raw, label in zip(texts, preds):
        val = int(label)
        results.append({
            "text": raw,
            "label": val,
            "prediction": "Grooming (1)" if val == 1 else "Normal (0)"
        })
    return {"results": results}