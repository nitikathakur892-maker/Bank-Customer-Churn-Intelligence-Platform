
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "outputs" / "models" / "best_churn_model.joblib"

# Load trained machine learning model
model = joblib.load(MODEL_PATH)

# Create FastAPI application
app = FastAPI(
    title="Bank Customer Churn Prediction API",
    description="Predict customer churn using a trained Random Forest model.",
    version="1.0.0"
)

# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Customer input structure
class CustomerData(BaseModel):
    CreditScore: int = Field(ge=350, le=850)
    Geography: str = Field(pattern="^(France|Germany|Spain)$")
    Gender: str = Field(pattern="^(Male|Female)$")
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=10)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Bank Customer Churn Prediction API is running!"
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame([customer.model_dump()])

    prediction = model.predict(customer_data)[0]
    probabilities = model.predict_proba(customer_data)[0]

    churn_class_index = list(model.classes_).index(1)
    churn_probability = float(probabilities[churn_class_index])

    if churn_probability < 0.30:
        risk_level = "Low"
    elif churn_probability < 0.60:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "churn_prediction": int(prediction),
        "churn_probability": round(churn_probability * 100, 2),
        "risk_level": risk_level,
        "message": (
            "Customer is likely to churn"
            if prediction == 1
            else "Customer is likely to stay"
        )
    }
