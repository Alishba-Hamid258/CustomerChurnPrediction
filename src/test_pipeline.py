import os
import json
import joblib
import pandas as pd
import numpy as np

# Import custom modules
from feature_engineering import TelcoPreprocessor

def test_pipeline():
    print("==================================================")
    print("   Running Sanity Checks on Churn prediction    ")
    print("==================================================")
    
    # 1. Test Ingested Data
    print("\n[Test 1/4] Checking Data Ingestion...")
    raw_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    if not os.path.exists(raw_path):
        print("[FAIL] FAILED: Raw data file not found.")
        return False
    df = pd.read_csv(raw_path)
    print(f"[PASS] PASSED: Found raw dataset with shape {df.shape}")
    
    # 2. Test Preprocessing Pipeline
    print("\n[Test 2/4] Verifying Preprocessor...")
    try:
        preprocessor = TelcoPreprocessor()
        X = df.drop(columns=['customerID', 'Churn'])
        X_proc = preprocessor.fit_transform(X)
        
        # Verify shape
        print(f"Engineered features shape: {X_proc.shape}")
        if X_proc.isnull().sum().sum() > 0:
            print("[FAIL] FAILED: Preprocessed features contain NaN values.")
            return False
        if len(preprocessor.feature_names_) != X_proc.shape[1]:
            print("[FAIL] FAILED: Feature names length mismatch.")
            return False
        print("[PASS] PASSED: Preprocessor successfully scaled and encoded data.")
    except Exception as e:
        print(f"[FAIL] FAILED: Preprocessor crashed with error: {e}")
        return False
        
    # 3. Test Trained Model Artifacts
    print("\n[Test 3/4] Verifying Model Artifacts...")
    model_path = os.path.join("models", "best_model.joblib")
    prep_path = os.path.join("models", "preprocessor.joblib")
    metrics_path = os.path.join("models", "metrics.json")
    
    if not os.path.exists(model_path):
        print("[WARN] WARNING: best_model.joblib not found. Run training script first.")
        return True
    if not os.path.exists(prep_path):
        print("[WARN] WARNING: preprocessor.joblib not found. Run training script first.")
        return True
        
    try:
        model = joblib.load(model_path)
        prep = joblib.load(prep_path)
        print("[PASS] PASSED: Model and preprocessor loaded successfully from disk.")
    except Exception as e:
        print(f"[FAIL] FAILED: Error loading saved model: {e}")
        return False
        
    # 4. Test Single Scoring Query
    print("\n[Test 4/4] Testing Single scoring simulation...")
    try:
        # Pick first row from raw dataset
        sample_row = df.drop(columns=['customerID', 'Churn']).iloc[[0]]
        
        # Preprocess
        sample_proc = prep.transform(sample_row)
        
        # Predict probability
        prob = model.predict_proba(sample_proc)[0, 1]
        print(f"Prediction probability: {prob:.4f}")
        
        if not (0.0 <= prob <= 1.0):
            print("[FAIL] FAILED: Prediction probability outside [0, 1] range.")
            return False
            
        print("[PASS] PASSED: Single scoring query runs and returns valid probability.")
    except Exception as e:
        print(f"[FAIL] FAILED: Error during scoring test: {e}")
        return False
        
    print("\n==================================================")
    print("[SUCCESS] ALL SANITY CHECKS COMPLETED SUCCESSFULLY!")
    print("==================================================")
    return True

if __name__ == "__main__":
    test_pipeline()
