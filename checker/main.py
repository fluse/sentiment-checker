from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Union, Optional

# Ensure older tokenizer API compatibility: provide `batch_encode_plus` if missing
try:
    from transformers import PreTrainedTokenizerBase
    if not hasattr(PreTrainedTokenizerBase, "batch_encode_plus"):
        def _batch_encode_plus(self, texts, *args, **kwargs):
            padding = kwargs.pop("padding", True)
            truncation = kwargs.pop("truncation", True)
            return_tensors = kwargs.pop("return_tensors", "pt")
            return self.__call__(texts, padding=padding, truncation=truncation, return_tensors=return_tensors)
        PreTrainedTokenizerBase.batch_encode_plus = _batch_encode_plus
except Exception:
    pass

from germansentiment import SentimentModel
from pathlib import Path
import os

app = FastAPI(title="Metaflow Sentiment API")

# Try to load a local finetuned model if present, otherwise fall back to germansentiment
BASE = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get("MODEL_PATH") or str(BASE / "model")
classifier = None
use_germansentiment = True
if Path(MODEL_PATH).exists():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
        model_tf = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        # use return_all_scores and post-process to match old API
        classifier = pipeline("text-classification", model=model_tf, tokenizer=tokenizer, return_all_scores=True)
        use_germansentiment = False
    except Exception:
        classifier = None

if use_germansentiment:
    model = SentimentModel()

class PredictRequest(BaseModel):
    text: Union[str, List[str]]
    output_probabilities: Optional[bool] = False


@app.get("/")
async def root():
    ui_file = BASE / "static" / "index.html"
    if ui_file.exists():
        return HTMLResponse(ui_file.read_text(encoding="utf-8"))
    return {"status": "ok", "info": "POST /check with JSON {text: str|[str], output_probabilities: bool}"}

@app.post("/check")
async def check(req: PredictRequest):
    texts = req.text if isinstance(req.text, list) else [req.text]
    if req.output_probabilities:
        if not use_germansentiment and classifier is not None:
            raw = classifier(texts)
            # raw: list (for each input) of list of {label, score}
            classes = [max(item, key=lambda x: x['score'])['label'] for item in raw]
            probabilities = [[ [d['label'], d['score']] for d in item ] for item in raw]
            return {"classes": classes, "probabilities": probabilities}
        else:
            classes, probabilities = model.predict_sentiment(texts, output_probabilities=True)
            return {"classes": classes, "probabilities": probabilities}
    else:
        if not use_germansentiment and classifier is not None:
            raw = classifier(texts)
            classes = [max(item, key=lambda x: x['score'])['label'] for item in raw]
            return {"result": classes if len(classes) > 1 else classes[0]}
        else:
            classes = model.predict_sentiment(texts)
            return {"result": classes if len(classes) > 1 else classes[0]}

@app.get("/labels")
async def get_labels():
    # If a local HF model is loaded, read labels from its config
    try:
        if not use_germansentiment and 'model_tf' in globals() and model_tf is not None:
            id2label = getattr(model_tf.config, 'id2label', None)
            if id2label:
                # id2label keys may be strings; convert to ints and sort
                items = sorted(((int(k), v) for k, v in id2label.items()), key=lambda x: x[0])
                labels = [v for _, v in items]
                return {"labels": labels}
    except Exception:
        pass

    # If labels.txt exists in MODEL_PATH, return that
    labels_file = Path(MODEL_PATH) / "labels.txt"
    if labels_file.exists():
        labels = [l.strip() for l in labels_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {"labels": labels}

    # Fallback to default three-class labels
    return {"labels": ["positive", "negative", "neutral"]}
