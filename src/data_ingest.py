import os
import urllib.request
import pandas as pd

def ingest_data(url: str, output_path: str):
    """
    Downloads the Telco Customer Churn dataset and saves it locally.
    """
    # Create directories if they do not exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Downloading dataset from: {url}")
    try:
        # Download the file
        urllib.request.urlretrieve(url, output_path)
        print(f"Dataset successfully saved to: {output_path}")
        
        # Load and verify the data
        df = pd.read_csv(output_path)
        print("\n--- Ingestion Verification ---")
        print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
        print("\nColumns:")
        print(list(df.columns))
        print("\nFirst 3 rows:")
        print(df.head(3))
        print("\nChurn class distribution:")
        print(df['Churn'].value_counts(normalize=True))
        print("-----------------------------\n")
        
    except Exception as e:
        print(f"Error during ingestion: {str(e)}")
        raise e

if __name__ == "__main__":
    DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    OUTPUT_FILE = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    ingest_data(DATA_URL, OUTPUT_FILE)
