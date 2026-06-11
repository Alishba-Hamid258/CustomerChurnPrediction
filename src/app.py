import os
import json
import requests
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Telco Churn Prediction Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Premium font and main layout */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Executive Card styling */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        color: white;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        text-align: center;
        margin-bottom: 15px;
    }
    
    .metric-title {
        font-size: 0.9rem;
        text-transform: uppercase;
        color: #94a3b8;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .metric-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 5px;
    }
    
    /* Churn Alert Box */
    .recommendation-card {
        background-color: #0f172a;
        border-left: 5px solid #0ea5e9;
        border-radius: 8px;
        padding: 18px;
        margin-top: 15px;
        color: #f1f5f9;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
    }
    
    .rec-high {
        border-left-color: #ef4444 !important;
        background-color: #451a1a;
    }
    
    .rec-med {
        border-left-color: #f59e0b !important;
        background-color: #452b1a;
    }
    
    .rec-low {
        border-left-color: #10b981 !important;
        background-color: #1a452a;
    }
</style>
""", unsafe_allow_html=True)

# API endpoint configuration
API_URL = "http://127.0.0.1:8000/api/v1"

# Helper to query the FastAPI endpoint
def query_predict_api(payload):
    try:
        response = requests.post(f"{API_URL}/predict-churn", json=payload, timeout=3)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    
    # Fallback to local model prediction if API is offline
    return predict_local(payload)

def predict_local(payload):
    # Try to predict using local files directly
    model_path = os.path.join("models", "best_model.joblib")
    prep_path = os.path.join("models", "preprocessor.joblib")
    metrics_path = os.path.join("models", "metrics.json")
    
    if not (os.path.exists(model_path) and os.path.exists(prep_path)):
        return None
        
    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    
    # Load metrics for model name
    best_model_name = "Best Model"
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                best_model_name = json.load(f).get("best_model_name", "Best Model")
        except:
            pass
            
    df_input = pd.DataFrame([payload])
    X_proc = preprocessor.transform(df_input)
    feature_names = preprocessor.feature_names_
    
    prob = float(model.predict_proba(X_proc)[0, 1])
    
    if prob < 0.30:
        risk_cat = "LOW"
    elif prob < 0.70:
        risk_cat = "MEDIUM"
    else:
        risk_cat = "HIGH"
        
    # Estimate contributions
    contributions = {}
    primary_driver = "None (Low Churn Risk)"
    
    model_name_lower = best_model_name.lower()
    if "xgboost" in model_name_lower:
        import xgboost as xgb
        try:
            booster = model.get_booster()
            dmat = xgb.DMatrix(X_proc)
            contribs = booster.predict(dmat, pred_contribs=True)[0][:-1]
            for name, val in zip(feature_names, contribs):
                contributions[name] = float(val)
        except:
            pass
            
    if not contributions:
        # Fallback approximation using importances
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            scaled_vals = X_proc.values[0]
            approx = scaled_vals * importances
            for name, val in zip(feature_names, approx):
                contributions[name] = float(val)
        elif hasattr(model, "coef_"):
            coefs = model.coef_[0]
            linear = coefs * X_proc.values[0]
            for name, val in zip(feature_names, linear):
                contributions[name] = float(val)
                
    if contributions:
        pos_contribs = {k: v for k, v in contributions.items() if v > 0}
        if pos_contribs:
            primary_driver = max(pos_contribs, key=pos_contribs.get)
            
    # Dynamic action recommendation
    recommended_action = "No action required. Customer exhibits healthy engagement."
    if risk_cat in ["MEDIUM", "HIGH"]:
        driver_lower = primary_driver.lower()
        if "contract_month-to-month" in driver_lower or "contract" in driver_lower:
            recommended_action = "Offer a contract upgrade (e.g. 1-year or 2-year contract) with a 15% discount on monthly charges."
        elif "tenure" in driver_lower:
            recommended_action = "Schedule a proactive loyalty outreach call and suggest a personalized subscription tier downgrade or custom bundle."
        elif "monthlycharges" in driver_lower:
            recommended_action = "Suggest service bundles or direct billing discounts, such as a $10 credit per month for the next 6 months."
        elif "techsupport" in driver_lower or "onlinesecurity" in driver_lower:
            recommended_action = "Propose a free 2-month trial of Premium Tech Support and Online Security services to build operational stickiness."
        elif "paymentmethod_electronic check" in driver_lower:
            recommended_action = "Prompt the customer to register for Automatic Credit Card or Bank Transfer payments, offering a $10 one-time account bill credit."
        elif "internetservice_fiber optic" in driver_lower:
            recommended_action = "Trigger a technical health check for fiber optic line quality, or offer a custom service discount."
        else:
            recommended_action = "Deploy a targeted marketing loyalty promotion (e.g., 20% discount coupon) and flag profile for customer success outreach."
            
    return {
        "churn_probability": prob,
        "risk_category": risk_cat,
        "primary_driver": primary_driver,
        "recommended_action": recommended_action,
        "feature_contributions": contributions
    }

# Load raw and test sets for visualization/loading profiles
@st.cache_data
def load_datasets():
    raw_path = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    test_path = os.path.join("data", "processed", "test_set.csv")
    
    raw_df = pd.read_csv(raw_path) if os.path.exists(raw_path) else None
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None
    
    return raw_df, test_df

raw_df, test_df = load_datasets()

# Page Title
st.title("🛡️ Telco Customer Churn & Retention Analytics")
st.markdown("Monitor ongoing customer telemetry, predict leaving risks, and trigger automated retention offers.")

# Sidebar Controls
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3121/3121608.png", width=70)
st.sidebar.header("Pipeline Control Center")

# Check backend health
api_online = False
try:
    health_resp = requests.get(f"{API_URL}/health", timeout=1)
    if health_resp.status_code == 200:
        api_online = health_resp.json().get("status") == "operational"
except:
    pass

if api_online:
    st.sidebar.success("● FastAPI Service: ONLINE")
else:
    st.sidebar.warning("○ FastAPI Service: OFFLINE (Running Local Fallback)")

# Load local models verification
models_trained = os.path.exists(os.path.join("models", "best_model.joblib"))
if models_trained:
    st.sidebar.success("● ML Models: TRAINED & LOADED")
else:
    st.sidebar.error("○ ML Models: UNTRAINED (Run train.py first)")

# Tabs Layout
tab_dashboard, tab_model, tab_profiler, tab_batch = st.tabs([
    "📈 Executive Dashboard", 
    "🤖 Model Evaluation Hub", 
    "🎯 Customer Risk Profiler", 
    "📁 Batch Churn Predictor"
])

# ----------------- Tab 1: Executive Dashboard -----------------
with tab_dashboard:
    if raw_df is None:
        st.warning("Raw dataset not found. Please run the ingestion script to download the Telco dataset.")
    else:
        # Calculate stats
        total_cust = len(raw_df)
        churn_rate = (raw_df['Churn'].astype(str).str.lower() == 'yes').mean()
        avg_monthly = raw_df['MonthlyCharges'].mean()
        
        # Clean TotalCharges for stat calculation
        total_charges_clean = pd.to_numeric(raw_df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)).fillna(0.0)
        avg_total = total_charges_clean.mean()
        
        # Stat cards row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Customer Base</div>
                <div class="metric-value">{total_cust:,}</div>
                <div class="metric-sub">Active & Historic Profiles</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Average Churn Rate</div>
                <div class="metric-value">{churn_rate:.2%}</div>
                <div class="metric-sub">Monthly Retrospective</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg. Monthly Bill</div>
                <div class="metric-value">${avg_monthly:.2f}</div>
                <div class="metric-sub">Per Account Charges</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Lifetime Value (Avg)</div>
                <div class="metric-value">${avg_total:.2f}</div>
                <div class="metric-sub">Accumulated charges</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("### Customer Behavior & Demographic Telemetry")
        
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            # 1. Churn by Contract Type
            contract_churn = raw_df.groupby('Contract')['Churn'].apply(lambda x: (x.astype(str).str.lower() == 'yes').mean()).reset_index()
            contract_churn.columns = ['Contract Type', 'Churn Rate']
            contract_churn['Churn Rate'] *= 100
            fig1 = px.bar(
                contract_churn, x='Contract Type', y='Churn Rate',
                title="Churn Rate by Contract Type (%)",
                color='Contract Type',
                color_discrete_sequence=['#ef4444', '#f59e0b', '#10b981'],
                text_auto='.1f'
            )
            fig1.update_layout(template="plotly_dark", height=350, yaxis_title="Churn Rate (%)")
            st.plotly_chart(fig1, use_container_width=True)
            
        with col_g2:
            # 2. Tenure distribution
            fig2 = px.histogram(
                raw_df, x='tenure', color='Churn',
                title="Tenure Distribution by Churn Status",
                color_discrete_map={'No': '#0ea5e9', 'Yes': '#ef4444'},
                barmode='overlay',
                opacity=0.75
            )
            fig2.update_layout(template="plotly_dark", height=350, xaxis_title="Tenure (Months)", yaxis_title="Customer Count")
            st.plotly_chart(fig2, use_container_width=True)
            
        col_g3, col_g4 = st.columns(2)
        with col_g3:
            # 3. Monthly charges vs Churn
            fig3 = px.box(
                raw_df, x='Churn', y='MonthlyCharges',
                title="Monthly Charges Distribution by Churn Status",
                color='Churn',
                color_discrete_map={'No': '#10b981', 'Yes': '#ef4444'}
            )
            fig3.update_layout(template="plotly_dark", height=350, xaxis_title="Churned?")
            st.plotly_chart(fig3, use_container_width=True)
            
        with col_g4:
            # 4. Churn by Internet Service
            internet_churn = raw_df.groupby('InternetService')['Churn'].apply(lambda x: (x.astype(str).str.lower() == 'yes').mean()).reset_index()
            internet_churn.columns = ['Internet Service Type', 'Churn Rate']
            internet_churn['Churn Rate'] *= 100
            fig4 = px.bar(
                internet_churn, x='Internet Service Type', y='Churn Rate',
                title="Churn Rate by Internet Service Type (%)",
                color='Internet Service Type',
                color_discrete_sequence=['#f59e0b', '#ef4444', '#10b981'],
                text_auto='.1f'
            )
            fig4.update_layout(template="plotly_dark", height=350, yaxis_title="Churn Rate (%)")
            st.plotly_chart(fig4, use_container_width=True)

# ----------------- Tab 2: Model Evaluation Hub -----------------
with tab_model:
    st.markdown("### Model Comparison & Evaluation Framework")
    
    # Load metrics from file
    metrics_file = os.path.join("models", "metrics.json")
    importances_file = os.path.join("models", "feature_importances.json")
    
    if not os.path.exists(metrics_file):
        st.info("No training metrics found. Please run the model training script `src/train.py` to compare models and generate performance metrics.")
    else:
        with open(metrics_file, "r") as f:
            metrics_data = json.load(f)
            
        best_model_name = metrics_data.get("best_model_name", "None")
        results = metrics_data.get("results", {})
        
        # Display Best Model Highlight
        st.success(f"🏆 **Optimized Champion Model Selected:** {best_model_name}")
        
        # Format results table
        res_list = []
        for model_name, score in results.items():
            res_list.append({
                "Model Architecture": model_name,
                "Accuracy": f"{score['accuracy']:.2%}",
                "Precision": f"{score['precision']:.2%}",
                "Recall (Sensitivity)": f"{score['recall']:.2%}",
                "F1 Score": f"{score['f1_score']:.2%}",
                "ROC-AUC": f"{score['roc_auc']:.2%}"
            })
            
        st.table(pd.DataFrame(res_list))
        
        # Bar chart comparison
        df_chart = []
        for model_name, score in results.items():
            df_chart.append({"Model": model_name, "Metric": "Recall", "Value": score['recall'] * 100})
            df_chart.append({"Model": model_name, "Metric": "Precision", "Value": score['precision'] * 100})
            df_chart.append({"Model": model_name, "Metric": "ROC-AUC", "Value": score['roc_auc'] * 100})
        df_chart = pd.DataFrame(df_chart)
        
        fig_comp = px.bar(
            df_chart, x="Model", y="Value", color="Metric",
            barmode="group",
            title="Comparison of Model Architecture Performance Tiers (%)",
            color_discrete_sequence=['#ef4444', '#0ea5e9', '#10b981']
        )
        fig_comp.update_layout(template="plotly_dark", height=400, yaxis_title="Percentage (%)")
        st.plotly_chart(fig_comp, use_container_width=True)
        
        # Global Feature Importance Plot
        if os.path.exists(importances_file):
            st.markdown("### Global Feature Importances (What Drives Churn Overall?)")
            st.markdown("These are the baseline feature weights extracted from the champion model, explaining the primary correlations driving predictions.")
            
            with open(importances_file, "r") as f:
                importances_data = json.load(f)
                
            df_imp = pd.DataFrame(importances_data).head(15) # Show top 15
            
            fig_imp = px.bar(
                df_imp, x="importance", y="feature",
                orientation="h",
                title="Top 15 Most Influential Features (Normalized Weights)",
                color="importance",
                color_continuous_scale="Viridis"
            )
            fig_imp.update_layout(template="plotly_dark", height=450, yaxis=dict(autorange="reversed"), xaxis_title="Relative Importance Weight")
            st.plotly_chart(fig_imp, use_container_width=True)

# ----------------- Tab 3: Customer Risk Profiler -----------------
with tab_profiler:
    st.markdown("### Interactive Single-Customer Churn Risk Scoring")
    st.markdown("Select an existing profile from the test pool to load their details, or toggling 'Custom Input' to test hypothetical scenarios.")
    
    col_sel, col_empty = st.columns([1, 2])
    with col_sel:
        profile_mode = st.radio("Profile Loading Mode", ["Load Existing Customer", "Enter Custom Metrics"], horizontal=True)
        
    cust_profile = {}
    
    if profile_mode == "Load Existing Customer":
        if test_df is None:
            st.warning("Test dataset not found. Please execute the training script to generate test_set.csv.")
            # Fallback custom inputs automatically
            profile_mode = "Enter Custom Metrics"
        else:
            cust_ids = test_df['customerID'].tolist()
            selected_id = st.selectbox("Select Customer ID", cust_ids)
            
            # Extract customer row
            cust_row = test_df[test_df['customerID'] == selected_id].iloc[0]
            st.info(f"Loaded Profile for Customer ID: **{selected_id}** | Ground Truth Churned: **{cust_row['Churn']}**")
            
            # Map values
            cust_profile = {
                "gender": str(cust_row['gender']),
                "SeniorCitizen": int(cust_row['SeniorCitizen']),
                "Partner": str(cust_row['Partner']),
                "Dependents": str(cust_row['Dependents']),
                "tenure": int(cust_row['tenure']),
                "PhoneService": str(cust_row['PhoneService']),
                "MultipleLines": str(cust_row['MultipleLines']),
                "InternetService": str(cust_row['InternetService']),
                "OnlineSecurity": str(cust_row['OnlineSecurity']),
                "OnlineBackup": str(cust_row['OnlineBackup']),
                "DeviceProtection": str(cust_row['DeviceProtection']),
                "TechSupport": str(cust_row['TechSupport']),
                "StreamingTV": str(cust_row['StreamingTV']),
                "StreamingMovies": str(cust_row['StreamingMovies']),
                "Contract": str(cust_row['Contract']),
                "PaperlessBilling": str(cust_row['PaperlessBilling']),
                "PaymentMethod": str(cust_row['PaymentMethod']),
                "MonthlyCharges": float(cust_row['MonthlyCharges']),
                "TotalCharges": str(cust_row['TotalCharges'])
            }
            
    if profile_mode == "Enter Custom Metrics":
        st.markdown("#### Input Custom Account Features")
        
        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            st.markdown("**Demographics**")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen?", ["No", "Yes"])
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            
            st.markdown("**Core Account Details**")
            tenure = st.slider("Tenure (Months stayed)", 0, 72, 12)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            
        with col_in2:
            st.markdown("**Service Profile**")
            phone = st.selectbox("Phone Service?", ["Yes", "No"])
            mult_lines = st.selectbox("Multiple Lines?", ["No phone service", "No", "Yes"] if phone == "Yes" else ["No phone service"])
            internet = st.selectbox("Internet Service Provider", ["DSL", "Fiber optic", "No"])
            
            if internet != "No":
                security = st.selectbox("Online Security Addon?", ["Yes", "No"])
                backup = st.selectbox("Online Backup Addon?", ["Yes", "No"])
                protection = st.selectbox("Device Protection Addon?", ["Yes", "No"])
                support = st.selectbox("Tech Support Addon?", ["Yes", "No"])
            else:
                security = "No internet service"
                backup = "No internet service"
                protection = "No internet service"
                support = "No internet service"
                
        with col_in3:
            st.markdown("**Media & Billing**")
            if internet != "No":
                tv = st.selectbox("Streaming TV?", ["Yes", "No"])
                movies = st.selectbox("Streaming Movies?", ["Yes", "No"])
            else:
                tv = "No internet service"
                movies = "No internet service"
                
            paperless = st.selectbox("Paperless Billing?", ["Yes", "No"])
            pay_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", 
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly_chg = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=65.0)
            total_chg = st.text_input("Total Charges ($) (Defaults to Monthly * Tenure)", value=str(round(monthly_chg * tenure, 2)))
            
        cust_profile = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": mult_lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": pay_method,
            "MonthlyCharges": monthly_chg,
            "TotalCharges": total_chg
        }
        
    # Trigger Scoring
    if not models_trained:
        st.error("Cannot score profiles. Please run train.py to build model weights first.")
    else:
        st.markdown("---")
        # Run prediction
        res = query_predict_api(cust_profile)
        
        if res is None:
            st.error("Prediction failed. Verify that models/best_model.joblib is trained and generated.")
        else:
            prob = res['churn_probability']
            risk_cat = res['risk_category']
            driver = res['primary_driver']
            action = res['recommended_action']
            contribs = res['feature_contributions']
            
            # Define CSS color classes for the cards
            rec_class = "recommendation-card"
            if risk_cat == "HIGH":
                rec_class += " rec-high"
                color_hex = "#ef4444"
            elif risk_cat == "MEDIUM":
                rec_class += " rec-med"
                color_hex = "#f59e0b"
            else:
                rec_class += " rec-low"
                color_hex = "#10b981"
                
            col_res1, col_res2 = st.columns([1, 1.2])
            
            with col_res1:
                st.markdown("#### Risk Assessment Summary")
                
                # Plotly gauge indicator chart
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': f"Risk Status: {risk_cat}", 'font': {'size': 20, 'color': color_hex}},
                    number = {'suffix': "%", 'font': {'size': 44, 'color': '#ffffff'}},
                    gauge = {
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                        'bar': {'color': color_hex},
                        'bgcolor': "#1e293b",
                        'borderwidth': 2,
                        'bordercolor': "#334155",
                        'steps': [
                            {'range': [0, 30], 'color': '#10b981'},
                            {'range': [30, 70], 'color': '#f59e0b'},
                            {'range': [70, 100], 'color': '#ef4444'}
                        ],
                    }
                ))
                fig_gauge.update_layout(template="plotly_dark", height=280, margin=dict(t=30, b=10, l=10, r=10))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Recommendation box
                st.markdown(f"""
                <div class="{rec_class}">
                    <h5 style="margin-top:0; font-weight:700;">Suggested Action Plan:</h5>
                    <p style="font-size:1.1rem; margin-bottom:5px;">{action}</p>
                    <hr style="border-top:1px solid rgba(255,255,255,0.2); margin:8px 0;">
                    <p style="font-size:0.85rem; color:rgba(255,255,255,0.7); margin-bottom:0;">
                        Primary Risk Driver: <strong>{driver}</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
            with col_res2:
                st.markdown("#### Churn Drivers (SHAP Local Feature Contributions)")
                st.markdown("This chart explains which features pushed the customer's churn risk higher (Red) or pulled it lower (Blue).")
                
                if contribs:
                    # Convert contributions to a DataFrame, sort by magnitude
                    df_contrib = pd.DataFrame({
                        "Feature": list(contribs.keys()),
                        "SHAP Value": list(contribs.values())
                    })
                    # Sort by absolute SHAP value to find top drivers
                    df_contrib["abs_value"] = df_contrib["SHAP Value"].abs()
                    df_top = df_contrib.sort_values(by="abs_value", ascending=False).head(10).copy()
                    
                    # Add colors
                    df_top["Color"] = np.where(df_top["SHAP Value"] > 0, "#ef4444", "#0ea5e9")
                    
                    # Horizontal Bar Chart
                    fig_waterfall = go.Figure(go.Bar(
                        x=df_top["SHAP Value"],
                        y=df_top["Feature"],
                        orientation='h',
                        marker_color=df_top["Color"],
                        text=df_top["SHAP Value"].apply(lambda x: f"{x:+.2f}"),
                        textposition='auto'
                    ))
                    fig_waterfall.update_layout(
                        template="plotly_dark",
                        height=350,
                        margin=dict(t=10, b=10, l=10, r=10),
                        yaxis=dict(autorange="reversed"),
                        xaxis_title="Log-Odds Contribution to Churn"
                    )
                    st.plotly_chart(fig_waterfall, use_container_width=True)
                else:
                    st.info("Feature contributions not available for this model type fallback.")

# ----------------- Tab 4: Batch Churn Predictor -----------------
with tab_batch:
    st.markdown("### Batch Churn Prediction Portal")
    st.markdown("Upload a customer CSV matching the original schema to compute churn risk, categorize high-threat profiles, and download action items in bulk.")
    
    # Template download
    if test_df is not None:
        template_df = test_df.drop(columns=['Churn']).head(5)
        csv_template = template_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download Batch Sample Template CSV",
            data=csv_template,
            file_name="telco_batch_template.csv",
            mime="text/csv"
        )
        
    uploaded_file = st.file_uploader("Upload CSV File for Scoring", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded CSV with {len(df_upload)} customer records!")
            
            # Predict button
            if st.button("🚀 Run Batch Prediction Pipeline"):
                if not models_trained:
                    st.error("Cannot score profiles. Please run train.py first.")
                else:
                    with st.spinner("Scoring customer database..."):
                        # Load models locally for fast batch operations
                        model_path = os.path.join("models", "best_model.joblib")
                        prep_path = os.path.join("models", "preprocessor.joblib")
                        
                        model = joblib.load(model_path)
                        preprocessor = joblib.load(prep_path)
                        
                        # Process batch
                        X_proc = preprocessor.transform(df_upload)
                        probs = model.predict_proba(X_proc)[:, 1]
                        
                        # Add prediction outputs
                        df_results = df_upload.copy()
                        df_results["Churn_Probability"] = np.round(probs, 4)
                        df_results["Risk_Category"] = np.where(probs < 0.30, "LOW", np.where(probs < 0.70, "MEDIUM", "HIGH"))
                        
                        # Set dynamic actions (Vectorized or mapped for speed)
                        # Let's map recommendations based on basic checks
                        actions = []
                        for p, contract, pm in zip(probs, df_upload['Contract'], df_upload['PaymentMethod']):
                            if p < 0.30:
                                actions.append("No action required. Customer exhibits healthy engagement.")
                            else:
                                if "Month-to-month" in str(contract):
                                    actions.append("Offer a contract upgrade (1-year/2-year) with a 15% discount.")
                                elif "Electronic check" in str(pm):
                                    actions.append("Prompt to register for automatic payments for a $10 billing credit.")
                                else:
                                    actions.append("Trigger targeted marketing loyalty promotion (20% discount coupon) and schedule check-in.")
                        df_results["Recommended_Action"] = actions
                        
                        # Render results
                        st.markdown("### Predictions Result Summary")
                        
                        # Summary cards
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Total Processed", len(df_results))
                        with c2:
                            high_count = (df_results["Risk_Category"] == "HIGH").sum()
                            st.metric("High Risk Customers", f"{high_count} ({high_count/len(df_results):.1%})")
                        with c3:
                            med_count = (df_results["Risk_Category"] == "MEDIUM").sum()
                            st.metric("Medium Risk Customers", f"{med_count} ({med_count/len(df_results):.1%})")
                            
                        # Show output preview
                        st.dataframe(df_results[['customerID', 'Contract', 'MonthlyCharges', 'Churn_Probability', 'Risk_Category', 'Recommended_Action']].head(20))
                        
                        # Download button
                        csv_results = df_results.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Full Scored Predictions CSV",
                            data=csv_results,
                            file_name="churn_predictions_export.csv",
                            mime="text/csv"
                        )
                        
        except Exception as e:
            st.error(f"Error reading CSV file structure: {str(e)}")
