"""
app.py
API FastAPI de prédiction du churn (utilise classifier.joblib).

Lancement : python pipeline_prefect.py --flow api
Documentation interactive : http://127.0.0.1:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn API")
_cache = {}


class Customer(BaseModel):
    """Caractéristiques d'un client (nom de colonne -> valeur)."""

    features: dict


def get_model():
    """Charge le modèle une seule fois."""
    if "model" not in _cache:
        try:
            _cache["model"] = joblib.load(MODEL_PATH)
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Modèle introuvable : lancez d'abord le flow train.",
            )
    return _cache["model"]


@app.get("/")
def root():
    return {"status": "ok", "message": "Churn API"}


@app.get("/features")
def features():
    """Liste des colonnes attendues par le modèle."""
    return {"features": list(get_model().feature_names_in_)}


@app.post("/predict")
def predict(customer: Customer):
    """Prédit si le client va partir (1) ou rester (0)."""
    model = get_model()
    expected = list(model.feature_names_in_)
    missing = [c for c in expected if c not in customer.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Colonnes manquantes : {missing}")
    row = pd.DataFrame([customer.features])[expected]
    prediction = int(model.predict(row)[0])
    return {"prediction": prediction, "churn": bool(prediction)}
