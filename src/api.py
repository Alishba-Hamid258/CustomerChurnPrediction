import os
import json
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

# Import custom preprocessor
from feature_engineering import TelcoPreprocessor

app = FastAPI(
    title="Customer Churn Prediction Engine",
    description="A FastAPI backend for scoring customer churn risk and identifying retention strategies.",
    version="1.0.0"
)

# Enable CORS for frontend dashboard calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths to models
MODEL_PATH = os.path.join("models", "best_model.joblib")
PREPROCESSOR_PATH = os.path.join("models", "preprocessor.joblib")
METRICS_PATH = os.path.join("models", "metrics.json")
IMPORTANCES_PATH = os.path.join("models", "feature_importances.json")

# In-memory store for model assets
model = None
preprocessor = None
metrics = {}
feature_importances = []

def load_assets():
    global model, preprocessor, metrics, feature_importances
    if os.path.exists(PREPROCESSOR_PATH):
        try:
            preprocessor = joblib.load(PREPROCESSOR_PATH)
            print("Successfully loaded preprocessor.")
        except Exception as e:
            print(f"Error loading preprocessor: {e}")
            
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            print("Successfully loaded best model.")
        except Exception as e:
            print(f"Error loading model: {e}")
            
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                metrics = json.load(f)
            print("Successfully loaded model metrics.")
        except Exception as e:
            print(f"Error loading metrics: {e}")
            
    if os.path.exists(IMPORTANCES_PATH):
        try:
            with open(IMPORTANCES_PATH, "r") as f:
                feature_importances = json.load(f)
            print("Successfully loaded feature importances.")
        except Exception as e:
            print(f"Error loading feature importances: {e}")

# Load assets on startup
load_assets()

# Request schema representing a customer profile
class CustomerProfile(BaseModel):
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., description="1 if senior citizen, 0 otherwise")
    Partner: str = Field(..., description="Yes or No")
    Dependents: str = Field(..., description="Yes or No")
    tenure: int = Field(..., description="Number of months customer has stayed with company")
    PhoneService: str = Field(..., description="Yes or No")
    MultipleLines: str = Field(..., description="No phone service, No, or Yes")
    InternetService: str = Field(..., description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field(..., description="No internet service, No, or Yes")
    OnlineBackup: str = Field(..., description="No internet service, No, or Yes")
    DeviceProtection: str = Field(..., description="No internet service, No, or Yes")
    TechSupport: str = Field(..., description="No internet service, No, or Yes")
    StreamingTV: str = Field(..., description="No internet service, No, or Yes")
    StreamingMovies: str = Field(..., description="No internet service, No, or Yes")
    Contract: str = Field(..., description="Month-to-month, One year, or Two year")
    PaperlessBilling: str = Field(..., description="Yes or No")
    PaymentMethod: str = Field(..., description="Electronic check, Mailed check, Bank transfer (automatic), or Credit card (automatic)")
    MonthlyCharges: float = Field(..., description="Monthly bill amount")
    TotalCharges: Optional[str] = Field("0.0", description="Total bill charges (or numeric float)")

# Response schema
class PredictionResponse(BaseModel):
    churn_probability: float
    risk_category: str
    primary_driver: str
    recommended_action: str
    feature_contributions: Dict[str, float]

@app.get("/api/v1/health")
def health_check():
    # Reload assets if they weren't loaded initially
    if model is None or preprocessor is None:
        load_assets()
        
    return {
        "status": "operational" if model is not None else "degraded",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "model_name": metrics.get("best_model_name", "None")
    }

@app.get("/api/v1/metrics")
def get_metrics():
    if not metrics:
        load_assets()
        if not metrics:
            raise HTTPException(status_code=404, detail="Model metrics have not been generated yet. Please run training pipeline.")
    return {
        "metrics": metrics,
        "feature_importances": feature_importances
    }

@app.post("/api/v1/predict-churn", response_model=PredictionResponse)
def predict_churn(profile: CustomerProfile):
    global model, preprocessor
    
    # Check assets
    if model is None or preprocessor is None:
        load_assets()
        if model is None or preprocessor is None:
            raise HTTPException(status_code=503, detail="Prediction models are not loaded on backend.")
            
    try:
        # Convert pydantic schema to dict and then to DataFrame (since preprocessor expects a DataFrame)
        input_dict = profile.dict()
        df_input = pd.DataFrame([input_dict])
        
        # Preprocess features
        X_processed = preprocessor.transform(df_input)
        feature_names = preprocessor.feature_names_
        
        # Predict Churn probability
        prob = float(model.predict_proba(X_processed)[0, 1])
        
        # Classify risk category
        if prob < 0.30:
            risk_cat = "LOW"
        elif prob < 0.70:
            risk_cat = "MEDIUM"
        else:
            risk_cat = "HIGH"
            
        # Calculate feature contributions
        contributions = {}
        primary_driver = "None (Low Churn Risk)"
        
        # Method: Check model type to compute contributions
        model_name = metrics.get("best_model_name", "").lower()
        
        if "xgboost" in model_name:
            import xgboost as xgb
            # Compute exact SHAP values using XGBoost's built-in prediction contributions
            booster = model.get_booster()
            dmat = xgb.DMatrix(X_processed)
            contribs = booster.predict(dmat, pred_contribs=True)[0]
            # First len(feature_names) are SHAP values, last is base value
            shap_vals = contribs[:-1]
            for name, val in zip(feature_names, shap_vals):
                contributions[name] = float(val)
        elif "logistic" in model_name:
            # Linear coefficients * feature value
            coefs = model.coef_[0]
            linear_contribs = coefs * X_processed.values[0]
            for name, val in zip(feature_names, linear_contribs):
                contributions[name] = float(val)
        else:
            # Random Forest and other models: approximate contribution using feature importance scaled by value
            importances = model.feature_importances_
            scaled_vals = X_processed.values[0]
            # Since Random Forest doesn't have direction, we correlate it with monthly charge / contract
            approx_contribs = scaled_vals * importances
            for name, val in zip(feature_names, approx_contribs):
                contributions[name] = float(val)
                
        # Filter contributions to identify primary drivers
        # We look for features that contributed MOST POSITIVELY to the churn log-odds (pushed probability higher)
        if contributions:
            # Sort by contribution values ascending/descending
            pos_contribs = {k: v for k, v in contributions.items() if v > 0}
            if pos_contribs:
                primary_driver = max(pos_contribs, key=pos_contribs.get)
            else:
                primary_driver = "None (Balanced Engagement)"
                
        # Generate Recommended Action based on the primary driver
        recommended_action = "No action required. Customer exhibits healthy engagement."
        
        if risk_cat in ["MEDIUM", "HIGH"]:
            driver_lower = primary_driver.lower()
            
            # 1. Month-to-month contracts are highly correlated with churn
            if "contract_month-to-month" in driver_lower or "contract" in driver_lower:
                recommended_action = "Offer a contract upgrade (e.g. 1-year or 2-year contract) with a 15% discount on monthly charges."
            # 2. Tenure indicates user lifespan issues
            elif "tenure" in driver_lower:
                recommended_action = "Schedule a proactive loyalty outreach call and suggest a personalized subscription tier downgrade or custom bundle."
            # 3. High monthly charges
            elif "monthlycharges" in driver_lower:
                recommended_action = "Suggest service bundles or direct billing discounts, such as a $10 credit per month for the next 6 months."
            # 4. Lack of Tech Support or Security services
            elif "techsupport" in driver_lower or "onlinesecurity" in driver_lower:
                recommended_action = "Propose a free 2-month trial of Premium Tech Support and Online Security services to build operational stickiness."
            # 5. Payment method electronic check
            elif "paymentmethod_electronic check" in driver_lower:
                recommended_action = "Prompt the customer to register for Automatic Credit Card or Bank Transfer payments, offering a $10 one-time account bill credit."
            # 6. Fiber Optic users might have high charges or speed issues
            elif "internetservice_fiber optic" in driver_lower:
                recommended_action = "Trigger a technical health check for fiber optic line quality, or offer a custom service discount."
            else:
                recommended_action = "Deploy a targeted marketing loyalty promotion (e.g., 20% discount coupon) and flag profile for customer success outreach."
                
        # Return structured prediction payload
        return PredictionResponse(
            churn_probability=prob,
            risk_category=risk_cat,
            primary_driver=primary_driver,
            recommended_action=recommended_action,
            feature_contributions=contributions
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
