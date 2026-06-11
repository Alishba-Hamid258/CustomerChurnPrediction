import os
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class TelcoPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
        # Lists of columns
        self.num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'charge_ratio', 'charges_per_tenure', 'total_services_subscribed']
        self.bin_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
        self.cat_cols = [
            'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
            'Contract', 'PaymentMethod'
        ]
        self.feature_names_ = None
        
    def _clean_and_derive(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Clean TotalCharges
        if 'TotalCharges' in df.columns:
            # Replace spaces with NaN
            df['TotalCharges'] = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
            # Fill NaN for tenure == 0 with 0.0
            df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
            
        # Ensure MonthlyCharges and tenure are numeric
        if 'MonthlyCharges' in df.columns:
            df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges']).fillna(0.0)
        if 'tenure' in df.columns:
            df['tenure'] = pd.to_numeric(df['tenure']).fillna(0.0)
            
        # Create derived features
        df['charge_ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1e-5)
        df['charges_per_tenure'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        # Calculate total services subscribed
        service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
                        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        total_services = np.zeros(len(df))
        for col in service_cols:
            if col in df.columns:
                val = df[col].astype(str)
                # Count as service if it's 'Yes' or if it's not 'No'/'No phone service'/'No internet service'
                is_phone_service = (col == 'PhoneService') & (val.str.lower() == 'yes')
                is_multiple_lines = (col == 'MultipleLines') & (val.str.lower() == 'yes')
                is_internet = (col == 'InternetService') & (val.str.lower() != 'no')
                is_other_service = (col not in ['PhoneService', 'MultipleLines', 'InternetService']) & (val.str.lower() == 'yes')
                
                total_services += (is_phone_service | is_multiple_lines | is_internet | is_other_service).astype(int)
        df['total_services_subscribed'] = total_services
        
        return df

    def fit(self, X: pd.DataFrame, y=None):
        X_clean = self._clean_and_derive(X)
        
        # Fit OneHotEncoder
        self.ohe.fit(X_clean[self.cat_cols])
        
        # Fit Scaler
        self.scaler.fit(X_clean[self.num_cols])
        
        # Save feature names
        cat_feature_names = list(self.ohe.get_feature_names_out(self.cat_cols))
        self.feature_names_ = self.num_cols + self.bin_cols + cat_feature_names
        
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_clean = self._clean_and_derive(X)
        
        # Scale numeric features
        num_scaled = self.scaler.transform(X_clean[self.num_cols])
        
        # Transform binary features (convert to 0/1)
        bin_mapped = np.zeros((len(X_clean), len(self.bin_cols)))
        for i, col in enumerate(self.bin_cols):
            if col in X_clean.columns:
                if col == 'gender':
                    bin_mapped[:, i] = (X_clean[col].astype(str).str.lower() == 'female').astype(int)
                elif col == 'SeniorCitizen':
                    bin_mapped[:, i] = pd.to_numeric(X_clean[col]).fillna(0).astype(int)
                else:
                    bin_mapped[:, i] = (X_clean[col].astype(str).str.lower() == 'yes').astype(int)
        
        # One-hot encode multi-class features
        cat_encoded = self.ohe.transform(X_clean[self.cat_cols])
        
        # Combine everything
        combined = np.hstack([num_scaled, bin_mapped, cat_encoded])
        
        return pd.DataFrame(combined, columns=self.feature_names_, index=X.index)

def save_features(raw_data_path: str, output_path: str):
    """
    Reads the raw data, applies basic parsing and saves the engineered dataset.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(raw_data_path)
    
    # Preprocessor fitting and transformation
    preprocessor = TelcoPreprocessor()
    X_processed = preprocessor.fit_transform(df)
    
    # Include target Churn variable mapped to binary
    if 'Churn' in df.columns:
        X_processed['Churn'] = (df['Churn'].astype(str).str.lower() == 'yes').astype(int)
    
    X_processed.to_csv(output_path, index=False)
    print(f"Engineered features shape: {X_processed.shape}")
    print(f"Engineered dataset saved to: {output_path}")

if __name__ == "__main__":
    raw_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    out_path = os.path.join("data", "processed", "features.csv")
    if os.path.exists(raw_path):
        save_features(raw_path, out_path)
    else:
        print(f"Error: Raw file not found at {raw_path}. Run ingest_data script first.")
