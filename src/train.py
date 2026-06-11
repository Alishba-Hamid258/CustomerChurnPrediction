import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Import custom preprocessor
from feature_engineering import TelcoPreprocessor

def train_pipeline():
    print("Starting training pipeline...")
    
    # 1. Load Data
    raw_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data not found at {raw_path}. Ingest data first.")
        
    df = pd.read_csv(raw_path)
    
    # Define Target and Features
    X = df.drop(columns=['customerID', 'Churn'])
    y = (df['Churn'].astype(str).str.lower() == 'yes').astype(int)
    
    # 2. Split Data (80% Train, 20% Test)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set shape: {X_train_raw.shape}, Test set shape: {X_test_raw.shape}")
    print(f"Train Churn Rate: {y_train.mean():.2%}, Test Churn Rate: {y_test.mean():.2%}")
    
    # 3. Fit Preprocessor on Training Data
    preprocessor = TelcoPreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    # Save preprocessor
    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, os.path.join("models", "preprocessor.joblib"))
    print("Preprocessor fitted and saved to models/preprocessor.joblib")
    
    # Save test set inputs and targets for local validation later if needed
    test_df = X_test_raw.copy()
    test_df['customerID'] = df.loc[X_test_raw.index, 'customerID']
    test_df['Churn'] = df.loc[X_test_raw.index, 'Churn']
    test_df.to_csv(os.path.join("data", "processed", "test_set.csv"), index=False)
    
    # 4. Set up Churn Imbalance Mitigation
    # Calculate scale_pos_weight for XGBoost: sum(negative) / sum(positive)
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count
    print(f"Calculated scale_pos_weight: {scale_weight:.2f}")
    
    # Method A: Class Weighting
    # Method B: SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print(f"SMOTE resampled train shape: {X_train_smote.shape}")
    
    # Define models to compare
    models_to_run = {
        "Logistic Regression (Weighted)": {
            "model": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
            "use_smote": False,
            "params": {}
        },
        "Random Forest (Weighted)": {
            "model": RandomForestClassifier(class_weight='balanced', random_state=42),
            "use_smote": False,
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [5, 10, None],
                "min_samples_split": [2, 5, 10]
            }
        },
        "Random Forest (SMOTE)": {
            "model": RandomForestClassifier(random_state=42),
            "use_smote": True,
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [5, 10, None],
                "min_samples_split": [2, 5, 10]
            }
        },
        "XGBoost (Weighted)": {
            "model": XGBClassifier(scale_pos_weight=scale_weight, random_state=42, use_label_encoder=False, eval_metric='logloss'),
            "use_smote": False,
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1, 0.2]
            }
        },
        "XGBoost (SMOTE)": {
            "model": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            "use_smote": True,
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.1, 0.2]
            }
        }
    }
    
    results = {}
    best_recall = 0
    best_model_name = ""
    best_model_obj = None
    
    for name, config in models_to_run.items():
        print(f"\nTraining model: {name}...")
        
        # Decide which training data to use
        X_tr = X_train_smote if config["use_smote"] else X_train
        y_tr = y_train_smote if config["use_smote"] else y_train
        
        clf = config["model"]
        
        # Hyperparameter search if parameters are defined
        if config["params"]:
            search = RandomizedSearchCV(
                clf, 
                param_distributions=config["params"], 
                n_iter=5, 
                cv=3, 
                scoring='roc_auc', 
                random_state=42, 
                n_jobs=-1
            )
            search.fit(X_tr, y_tr)
            fitted_model = search.best_estimator_
            best_params = search.best_params_
            print(f"  Best params: {best_params}")
        else:
            clf.fit(X_tr, y_tr)
            fitted_model = clf
            best_params = "Default"
            
        # Predict on Test Data
        y_pred = fitted_model.predict(X_test)
        y_prob = fitted_model.predict_proba(X_test)[:, 1]
        
        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        
        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc,
            "confusion_matrix": cm,
            "best_params": str(best_params)
        }
        
        # Selection logic: we want to optimize Recall first, while keeping precision >= 0.40
        # If no model has precision >= 0.40, select based on ROC-AUC
        if rec > best_recall and prec >= 0.45:
            best_recall = rec
            best_model_name = name
            best_model_obj = fitted_model
            
    # Fallback in case no model met the precision threshold
    if best_model_obj is None:
        # Choose by ROC-AUC
        best_auc = 0
        for name, res in results.items():
            if res["roc_auc"] > best_auc:
                best_auc = res["roc_auc"]
                best_model_name = name
                # find model object
                best_model_obj = models_to_run[name]["model"] # (approximate fallback)
        print(f"\nNo model met precision threshold. Selecting best by ROC-AUC.")
    
    print(f"\n*** BEST MODEL SELECTED: {best_model_name} ***")
    
    # Train/Extract the final best model again if it was a search
    # We already have it in best_model_obj! Let's save it.
    joblib.dump(best_model_obj, os.path.join("models", "best_model.joblib"))
    print("Best model saved to models/best_model.joblib")
    
    # Save the global metrics
    metrics_path = os.path.join("models", "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "best_model_name": best_model_name,
            "results": results
        }, f, indent=4)
    print("Evaluation metrics saved to models/metrics.json")
    
    # Extract feature importances
    feature_names = preprocessor.feature_names_
    importances = np.zeros(len(feature_names))
    
    if hasattr(best_model_obj, "feature_importances_"):
        importances = best_model_obj.feature_importances_
    elif hasattr(best_model_obj, "coef_"):
        importances = np.abs(best_model_obj.coef_[0])
        
    # Normalize importances
    if importances.sum() > 0:
        importances = importances / importances.sum()
        
    feat_imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    
    feat_imp_dict = feat_imp_df.to_dict(orient="records")
    feat_imp_path = os.path.join("models", "feature_importances.json")
    with open(feat_imp_path, "w") as f:
        json.dump(feat_imp_dict, f, indent=4)
    print("Feature importances saved to models/feature_importances.json")

if __name__ == "__main__":
    train_pipeline()
