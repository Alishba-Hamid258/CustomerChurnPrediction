# 🛡️ End-to-End Customer Churn Prediction & Risk Mitigation Platform

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.90+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red.svg)](https://streamlit.io/)
[![ML Framework](https://img.shields.io/badge/Scikit--Learn-1.0+-orange.svg)](https://scikit-learn.org/)

An end-to-end predictive machine learning pipeline that monitors ongoing customer behavior signals, scores real-time churn probabilities, explains risk drivers, and delivers targeted mitigation recommendations. The system is built using the **IBM Telco Customer Churn dataset** and features a serialized preprocessing pipeline, a comparative ML benchmarking suite, a **FastAPI backend microservice**, and an **interactive Streamlit frontend dashboard**.

---

## 🏗️ Technical System Architecture

```
+-----------------------------------------------------------+
|                  1. Raw Data Ingestion                    |
|  - Telco Customer Churn CSV (from IBM GitHub)             |
+-----------------------------+-----------------------------+
                              |
                              v
+-----------------------------------------------------------+
|                2. Preprocessing & Features                |
|  - Convert TotalCharges to float & impute nulls           |
|  - Encode Demographics, Services, Contract options        |
|  - Engineer ratio features (e.g. Charges relative to tenure) |
+-----------------------------+-----------------------------+
                              |
                              v
+-----------------------------------------------------------+
|             3. Imbalance Mitigation & Training            |
|  - SMOTE Resampling / Class Weighting                     |
|  - Logistic Regression vs. Random Forest vs. XGBoost      |
|  - Hyperparameter tuning (RandomizedSearchCV)             |
+-----------------------------+-----------------------------+
                              |
                              v
+-----------------------------------------------------------+
|               4. Model & Explainer Artifacts              |
|  - Saved models (joblib) & Feature Importance matrices    |
+-----------------------------+-----------------------------+
               /                             \
              v                               v
+---------------------------+   +---------------------------+
|   5. FastAPI Backend      |   |   6. Streamlit Frontend   |
|  - POST /predict-churn    |   |  - Telemetry Overview     |
|  - GET /metrics & health  |   |  - Interactive Predictor  |
|  - Explains risk drivers  |   |  - Batch Churn Predictor  |
+---------------------------+   +---------------------------+
```

---

## 📊 Model Performance Benchmarks

Multiple machine learning models and class imbalance mitigation strategies were evaluated on the test set (20% split). The best model was selected prioritizing **Recall** (catching actual churners) while maintaining a reasonable **Precision** (avoiding false alarms):

| Model Architecture | Accuracy | Precision | Recall (Primary Target) | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression (Weighted)** | 74.24% | 50.96% | 78.34% | 61.75% | 84.73% |
| **Random Forest (Weighted)** 🏆 | **73.67%** | **50.25%** | **81.28%** | **62.10%** | **84.07%** |
| **Random Forest (SMOTE)** | 76.86% | 55.11% | 69.25% | 61.37% | 83.59% |
| **XGBoost (Weighted)** | 75.30% | 52.27% | 79.95% | 63.21% | 84.15% |
| **XGBoost (SMOTE)** | 78.28% | 58.63% | 61.76% | 60.16% | 83.92% |

* **Champion Model Selection:** Random Forest (Weighted) was chosen because it successfully flags **81.28% of actual churners** (Recall) while maintaining a **50.25% Precision**, ensuring retention campaigns are highly targeted and cost-efficient.

---

## 🚀 Getting Started

### 1. Setup Environment
First, clone the repository and navigate into the folder:
```bash
git clone https://github.com/Alishba-Hamid258/CustomerChurnPrediction.git
cd CustomerChurnPrediction
```

Create and activate a virtual environment:
```bash
# Create
python -m venv venv

# Activate (Windows)
.\venv\Scripts\Activate.ps1

# Activate (macOS/Linux)
source venv/bin/activate
```

Install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Automatic Startup (Windows)
If you are on Windows, you can download the data, run the feature engineering, train the models, and start all services concurrently with a single script:
```powershell
powershell -ExecutionPolicy Bypass -File run.ps1
```

### 3. Manual Startup (Any OS)
If you want to run the pipeline manually:

* **Step A: Ingest the raw data**
  ```bash
  python src/data_ingest.py
  ```
* **Step B: Run Feature Engineering**
  ```bash
  python src/feature_engineering.py
  ```
* **Step C: Train the Models**
  ```bash
  python src/train.py
  ```
* **Step D: Start FastAPI Backend**
  ```bash
  python src/api.py
  ```
  *(API runs on `http://127.0.0.1:8000`)*
* **Step E: Start Streamlit Frontend**
  ```bash
  streamlit run src/app.py
  ```
  *(Dashboard runs on `http://localhost:8501`)*

---

## 🔌 API Documentation

### `POST /api/v1/predict-churn`
Evaluates a customer's real-time churn risk.

**Request Payload:**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 3,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.00,
  "TotalCharges": "285.00"
}
```

**Response Payload:**
```json
{
  "churn_probability": 0.8142,
  "risk_category": "HIGH",
  "primary_driver": "Contract_Month-to-month",
  "recommended_action": "Offer a contract upgrade (e.g. 1-year or 2-year contract) with a 15% discount on monthly charges.",
  "feature_contributions": {
    "tenure": -0.154,
    "MonthlyCharges": 0.089,
    "Contract_Month-to-month": 0.382,
    "PaymentMethod_Electronic check": 0.124,
    "InternetService_Fiber optic": 0.231
  }
}
```

---

## 🛠️ Verification Tests
The platform features an automated sanity check suite that validates data shapes, preprocesses outputs, checks saved model files, and tests a prediction classification query:
```bash
python src/test_pipeline.py
```
