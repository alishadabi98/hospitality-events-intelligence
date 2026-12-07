"""Small REST API for the cancellation model.

Run:  uvicorn app.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import joblib
from fastapi import FastAPI, HTTPException

from hei.models.cancellation import MODEL_FILE, score
from hei.serving import Booking, to_frame

app = FastAPI(title="Booking cancellation risk", version="0.1.0")
_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_FILE.exists():
            raise HTTPException(503, "Model not trained yet. Run: python -m hei.models.cancellation")
        _bundle = joblib.load(MODEL_FILE)
    return _bundle


@app.get("/health")
def health():
    return {"status": "ok", "model_available": MODEL_FILE.exists()}


@app.post("/predict")
def predict(bookings: list[Booking]):
    if not bookings:
        raise HTTPException(422, "Send at least one booking")
    bundle = get_bundle()
    probs = score(bundle, to_frame(bookings))
    return [{"cancel_probability": round(float(p), 4), "overbook": bool(p >= bundle["threshold"])}
            for p in probs]
