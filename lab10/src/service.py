import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "lab08/results/baseline.onnx"


def preprocess(image):
    if not isinstance(image, list) or len(image) != 28 or any(
        not isinstance(row, list) or len(row) != 28 for row in image
    ):
        raise ValueError("Expected a 28x28 array")
    if any(type(x) not in (int, float) or not 0 <= x <= 1
           for row in image for x in row):
        raise ValueError("Pixels must be finite numbers in [0,1]")
    return (np.asarray(image, dtype=np.float32) - 0.286) / 0.353


def load():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def predict(model, batch):
    logits = model.run(None, {model.get_inputs()[0].name: batch[:, None]})[0]
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


@asynccontextmanager
async def lifespan(app):
    app.state.model = load()
    yield
    app.state.model = None


app = FastAPI(lifespan=lifespan)
app.state.log = ROOT / "logs/requests.jsonl"


@app.middleware("http")
async def audit(request: Request, call_next):
    start = time.perf_counter()
    entry = dict(time=datetime.now(timezone.utc).isoformat(), path=request.url.path,
                 method=request.method, status=500, input_hash=None, prediction=None,
                 confidence=None, brightness=None)
    request.state.entry = entry
    try:
        body = await request.body()
        if body:
            entry["input_hash"] = hashlib.sha256(body).hexdigest()
        response = await call_next(request)
        entry["status"] = response.status_code
        return response
    finally:
        entry["latency_ms"] = (time.perf_counter() - start) * 1000
        path = app.state.log
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("a", encoding="utf8") as f:
            f.write(json.dumps(entry) + "\n")


@app.get("/health")
def health():
    return {"ready": app.state.model is not None}


@app.post("/predict")
async def classify(request: Request):
    try:
        data = await request.json()
        if not isinstance(data, dict) or set(data) != {"image"}:
            raise ValueError("Expected one field named image")
        x = preprocess(data["image"])
    except (ValueError, RecursionError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    probs = predict(app.state.model, x[None])[0]
    request.state.entry.update(prediction=int(probs.argmax()), confidence=float(probs.max()),
                               brightness=float(np.mean(data["image"])))
    return {"probabilities": probs.tolist()}
