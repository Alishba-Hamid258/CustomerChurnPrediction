Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "   Starting Customer Churn Prediction Pipeline    " -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# 1. Check Data Ingestion
Write-Host "`n[Step 1/4] Checking Data Ingestion..." -ForegroundColor Yellow
if (!(Test-Path "data/raw/Telco-Customer-Churn.csv")) {
    Write-Host "Downloading raw dataset..." -ForegroundColor Gray
    python src/data_ingest.py
} else {
    Write-Host "Raw dataset already exists. Skipping download." -ForegroundColor Green
}

# 2. Preprocess & Feature Engineering
Write-Host "`n[Step 2/4] Engineering Features..." -ForegroundColor Yellow
python src/feature_engineering.py

# 3. Model Training
Write-Host "`n[Step 3/4] Training & Optimizing ML Models..." -ForegroundColor Yellow
python src/train.py

# 4. Starting Services
Write-Host "`n[Step 4/4] Starting Microservice Backend & Frontend Dashboard..." -ForegroundColor Yellow

# Start FastAPI in a new process
Write-Host "Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Gray
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python src/api.py"

# Start Streamlit in a new process
Write-Host "Starting Streamlit Dashboard..." -ForegroundColor Gray
Start-Process powershell -ArgumentList "-NoExit", "-Command", "streamlit run src/app.py"

Write-Host "`nAll components initialized successfully!" -ForegroundColor Green
Write-Host "Dashboard should open automatically in your browser." -ForegroundColor Green
Write-Host "FastAPI Docs: http://127.0.0.1:8000/docs" -ForegroundColor Green
Write-Host "Streamlit App: http://localhost:8501" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Cyan
