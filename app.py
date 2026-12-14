from pathlib import Path
from typing import List, Union

import os
import uvicorn
import gradio as gr
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

vectorizer = joblib.load(ARTIFACTS_DIR / "tfidf_vectorizer.joblib")
model = joblib.load(ARTIFACTS_DIR / "svm_linear_pan12.joblib")

app = FastAPI(title="Grooming Detection API")


class PredictRequest(BaseModel):
    text: Union[str, List[str]]


@app.post("/predict")
def predict_api(payload: PredictRequest):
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
            "prediction": "Grooming (1)" if val == 1 else "Normal (0)",
        })
    return {"results": results}


def predict_ui(text: str):
    if not text or not text.strip():
        return "Masukkan teks chat terlebih dahulu."
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    label = int(model.predict(features)[0])
    return "Grooming (1)" if label == 1 else "Normal (0)"


demo = gr.Interface(
    fn=predict_ui,
    inputs=gr.Textbox(lines=3, placeholder="Ketik pesan chat di sini..."),
    outputs=gr.Textbox(label="Hasil Prediksi"),
    title="Deteksi Grooming (LinearSVC + TF-IDF)",
)

# Tempelkan UI Gradio ke FastAPI
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)