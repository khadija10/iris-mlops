import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List

# ── Chargement du modèle au démarrage ────────────────────────────────────────
try:
    artifact = joblib.load("model.pkl")
    model        = artifact["model"]
    scaler       = artifact["scaler"]
    target_names = artifact["target_names"]
    print("Modèle chargé avec succès.")
except FileNotFoundError:
    raise RuntimeError("model.pkl introuvable. Lance d'abord train.py.")

# ── Application FastAPI ───────────────────────────────────────────────────────
app = FastAPI(
    title="Iris Prediction API",
    description="API de prédiction d'espèce de fleur Iris (MLOps mini projet)",
    version="1.0.0",
)

# ── Schémas de données ────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    features: List[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        example=[5.1, 3.5, 1.4, 0.2],
        description="[sepal_length, sepal_width, petal_length, petal_width] en cm",
    )

class PredictResponse(BaseModel):
    prediction: str
    class_index: int
    probabilities: dict

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", summary="Vérification de l'état du service")
def health():
    return {"status": "ok", "model": "KNN Iris", "version": "1.0.0"}


@app.post("/predict", response_model=PredictResponse, summary="Prédiction d'espèce Iris")
def predict(request: PredictRequest):
    try:
        X = np.array(request.features).reshape(1, -1)
        X_scaled = scaler.transform(X)

        class_index  = int(model.predict(X_scaled)[0])
        prediction   = target_names[class_index]
        probas       = model.predict_proba(X_scaled)[0]

        probabilities = {
            name: round(float(prob), 4)
            for name, prob in zip(target_names, probas)
        }

        return PredictResponse(
            prediction=prediction,
            class_index=class_index,
            probabilities=probabilities,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))