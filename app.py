from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

from model_pipeline import load_model

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API de prediction du Customer Churn",
    version="1.0"
)

MODEL_PATH = "classifier.joblib"
model = load_model(MODEL_PATH)


# Donnees du client
class CustomerData(BaseModel):
    CreditScore: int
    Gender: str
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


# Structure de la reponse
class PredictionResponse(BaseModel):
    prediction: int
    result: str


@app.get("/")
def home():
    return {"message": "Customer Churn API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):

    try:
        data = customer.model_dump()

        if data["Gender"] not in ["Female", "Male"]:
            raise HTTPException(
                status_code=400,
                detail="Gender must be Female or Male"
            )

        data["Gender"] = 0 if data["Gender"] == "Female" else 1

        df = pd.DataFrame([data])

        prediction = int(model.predict(df)[0])

        return PredictionResponse(
            prediction=prediction,
            result="Churn" if prediction == 1 else "No Churn"
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
