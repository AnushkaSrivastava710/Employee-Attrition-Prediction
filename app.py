import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys

# Ensure scripts module can be imported
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from scripts.train_pipeline import main as train_model
# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Attrition ML Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- LOAD ARTIFACTS ---
@st.cache_resource
def load_artifacts():
    model_dir = "Model"
    best_model = joblib.load(os.path.join(model_dir, "best_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(model_dir, "label_encoders.pkl"))
    
    with open(os.path.join(model_dir, "feature_names.json"), "r") as f:
        feature_names = json.load(f)
        
    with open(os.path.join(model_dir, "best_model_name.json"), "r") as f:
        model_info = json.load(f)
        
    return best_model, scaler, label_encoders, feature_names, model_info

try:
    best_model, scaler, label_encoders, feature_names, model_info = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts. Make sure the 'Model' folder exists and contains all required files. Details: {e}")
    st.stop()

# --- PREPROCESSING FUNCTIONS ---
USELESS_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
TARGET_COL = "Attrition"

def preprocess_data(df):
    df_clean = df.copy()
    
    # 1. Clean Data
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.drop(columns=USELESS_COLS, errors='ignore')
    if TARGET_COL in df_clean.columns:
        df_clean = df_clean.drop(columns=[TARGET_COL])
        
    # 2. Engineer Features
    df_clean["TenureRatio"] = df_clean["YearsAtCompany"] / (df_clean["TotalWorkingYears"] + 1)
    df_clean["IncomePerYearExp"] = df_clean["MonthlyIncome"] / (df_clean["TotalWorkingYears"] + 1)
    df_clean["PromotionGap"] = df_clean["YearsAtCompany"] - df_clean["YearsSinceLastPromotion"]
    df_clean["AvgSatisfaction"] = df_clean[["JobSatisfaction","EnvironmentSatisfaction",
                                 "RelationshipSatisfaction","WorkLifeBalance"]].mean(axis=1)
                                 
    # 3. Label Encoding (Using pre-trained encoders)
    for col, le in label_encoders.items():
        if col in df_clean.columns:
            # Handle unseen labels by assigning a default or mode, here we just use try-except for simplicity
            # In a strict production environment, unseen categories should be mapped to an 'Unknown' class.
            df_clean[col] = df_clean[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df_clean[col] = le.transform(df_clean[col])
            
    # Ensure columns match training data
    missing_cols = set(feature_names) - set(df_clean.columns)
    for c in missing_cols:
        df_clean[c] = 0
    df_clean = df_clean[feature_names]
    
    # 4. Scaling
    X_scaled = scaler.transform(df_clean)
    return df_clean, X_scaled


# --- MAIN APP ---
tab1, tab2, tab3 = st.tabs(["📊 Main Dashboard", "👤 Single Employee Prediction", "📊 Model Training Results"])

with tab1:
    st.markdown("<h1 style='text-align: center;'>Employee Attrition Prediction Dashboard</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='text-align: center;'><b>Active Model:</b> <code>{model_info['best_model']}</code> (Trained F1-Score: <code>{model_info['metrics']['f1']:.4f}</code>)</p>", unsafe_allow_html=True)

    # Layout container: Upload Data on left, Charts on right
    top_col1, top_col2 = st.columns([1, 2.5])

    with top_col1:
        st.markdown("### Upload Data")
        uploaded_file = st.file_uploader("Upload your HR CSV data", type=["csv"], label_visibility="collapsed")

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        
        with st.spinner("Processing data and running model..."):
            processed_df, X_scaled = preprocess_data(raw_df)
            
            # Predictions
            predictions = best_model.predict(X_scaled)
            probabilities = best_model.predict_proba(X_scaled)[:, 1]
            
            results_df = raw_df.copy()
            results_df["Attrition_Prediction"] = ["Yes" if p == 1 else "No" for p in predictions]
            results_df["Attrition_Risk_Probability"] = probabilities
            
            # KPIs
            total_employees = len(results_df)
            at_risk = sum(predictions)
            avg_tenure = results_df[results_df["Attrition_Prediction"] == "Yes"]["YearsAtCompany"].mean() if "YearsAtCompany" in results_df.columns else 0.0

        with top_col2:
            import plotly.express as px
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                if "YearsAtCompany" in results_df.columns:
                    trend_data = results_df.groupby("YearsAtCompany")["Attrition_Risk_Probability"].mean().reset_index()
                    trend_data["Attrition_Risk_Probability"] = trend_data["Attrition_Risk_Probability"] * 100
                    fig_trend = px.line(trend_data, x="YearsAtCompany", y="Attrition_Risk_Probability", 
                                        title="Attrition Trend",
                                        labels={"YearsAtCompany": "Years at Company", "Attrition_Risk_Probability": "Risk (%)"})
                    fig_trend.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=250)
                    st.plotly_chart(fig_trend, use_container_width=True)
                else:
                    st.info("Attrition Trend requires 'YearsAtCompany' column.")
                    
            with chart_col2:
                def categorize_risk(prob):
                    if prob < 0.25: return "Low"
                    elif prob < 0.50: return "Medium"
                    elif prob < 0.75: return "High"
                    else: return "Critical"
                    
                results_df["Risk_Category"] = results_df["Attrition_Risk_Probability"].apply(categorize_risk)
                risk_counts = results_df["Risk_Category"].value_counts().reset_index()
                risk_counts.columns = ["Risk_Category", "Count"]
                
                fig_pie = px.pie(risk_counts, names="Risk_Category", values="Count", 
                                 title="Risk Distribution",
                                 color="Risk_Category", 
                                 color_discrete_map={"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728", "Critical": "#8c564b"})
                fig_pie.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=250)
                st.plotly_chart(fig_pie, use_container_width=True)

        # Metric Dashboard (Row at the bottom)
        st.markdown("<br>", unsafe_allow_html=True)
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Total Employees", f"{total_employees:,}")
        m_col2.metric("Active Attrition Risk", f"{at_risk:,}")
        m_col3.metric("Avg Tenure", f"{avg_tenure:.1f} yrs")

        st.markdown("---")
        
        # Keep the continuous learning and detailed prediction features in an expander to maintain functionality
        with st.expander("Advanced Features & Details"):
            st.dataframe(results_df.style.background_gradient(subset=['Attrition_Risk_Probability'], cmap='Reds'))
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions as CSV", data=csv, file_name='attrition_predictions.csv', mime='text/csv')
            
            has_labels = "Attrition" in raw_df.columns
            if has_labels:
                st.info("💡 **Continuous Learning**: This dataset contains 'Attrition' labels.")
                if st.button("🧠 Learn from this Data & Update Model"):
                    with st.spinner("Retraining model..."):
                        master_path = "dataset.csv"
                        if os.path.exists(master_path):
                            master_df = pd.read_csv(master_path)
                            updated_df = pd.concat([master_df, raw_df], ignore_index=True).drop_duplicates()
                            updated_df.to_csv(master_path, index=False)
                        else:
                            raw_df.to_csv(master_path, index=False)
                        best_name, metrics = train_model(master_path)
                        st.cache_resource.clear()
                        st.success(f"Model updated! New Active Model: {best_name} (F1: {metrics['f1']:.4f})")
                        st.rerun()

    else:
        with top_col2:
            st.info("👈 Please upload your HR dataset to view the dashboard.")

with tab2:
    st.header("Single Employee Prediction")
    st.write("Enter the key details of an employee to calculate their attrition risk.")
    
    with st.form("single_prediction_form"):
        col1, col2 = st.columns(2)
        
        # We will use some default values for the 30+ features, and only expose the most important ones.
        # This simplifies the UI significantly.
        with col1:
            age = st.number_input("Age", min_value=18, max_value=65, value=30)
            monthly_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=20000, value=5000)
            job_role = st.selectbox("Job Role", label_encoders["JobRole"].classes_)
            over_time = st.selectbox("OverTime", ["Yes", "No"])
            
        with col2:
            total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=5)
            years_at_company = st.number_input("Years at Company", min_value=0, max_value=40, value=3)
            job_satisfaction = st.slider("Job Satisfaction (1-4)", min_value=1, max_value=4, value=3)
            env_satisfaction = st.slider("Environment Satisfaction (1-4)", min_value=1, max_value=4, value=3)
            
        submit_button = st.form_submit_button(label="Predict Attrition Risk", type="primary")
        
        if submit_button:
            # Create a dummy dataframe with a single row of average/default values for ALL features
            # (In a real scenario, you'd calculate average/mode from your training data)
            dummy_data = {
                "Age": age, "MonthlyIncome": monthly_income, "JobRole": job_role, 
                "OverTime": over_time, "TotalWorkingYears": total_working_years, 
                "YearsAtCompany": years_at_company, "JobSatisfaction": job_satisfaction,
                "EnvironmentSatisfaction": env_satisfaction,
                
                # Defaults for everything else
                "BusinessTravel": "Travel_Rarely", "DailyRate": 800, "Department": "Research & Development",
                "DistanceFromHome": 5, "Education": 3, "EducationField": "Life Sciences",
                "Gender": "Male", "HourlyRate": 60, "JobInvolvement": 3, "JobLevel": 2,
                "MaritalStatus": "Married", "MonthlyRate": 14000, "NumCompaniesWorked": 2,
                "PercentSalaryHike": 15, "PerformanceRating": 3, "RelationshipSatisfaction": 3,
                "StockOptionLevel": 0, "TrainingTimesLastYear": 2, "WorkLifeBalance": 3,
                "YearsInCurrentRole": 2, "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2
            }
            
            single_df = pd.DataFrame([dummy_data])
            _, X_scaled_single = preprocess_data(single_df)
            
            prob = best_model.predict_proba(X_scaled_single)[0][1]
            pred = best_model.predict(X_scaled_single)[0]
            
            st.markdown("---")
            if pred == 1:
                st.error(f"### High Risk of Attrition! ({prob*100:.1f}%)")
                st.write("This employee exhibits patterns similar to those who have left the company.")
            else:
                st.success(f"### Low Risk of Attrition. ({prob*100:.1f}%)")
                st.write("This employee is likely to stay.")

with tab3:
    st.header("📊 Machine Learning Model Comparison")
    st.write("Compare the performance of the three AI algorithms (Logistic Regression, Random Forest, XGBoost) during their last training session.")
    
    results_path = os.path.join("Model", "all_models_results.json")
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            all_results = json.load(f)
            
        if all_results:
            import plotly.express as px
            import plotly.graph_objects as go
            
            # Format data for plotting
            models = list(all_results.keys())
            metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
            
            # Create a dataframe for Plotly
            plot_df = pd.DataFrame(all_results).T.reset_index()
            plot_df.rename(columns={'index': 'Model'}, inplace=True)
            
            # Melt dataframe for grouped bar chart
            melted_df = pd.melt(plot_df, id_vars=['Model'], value_vars=metrics, 
                                var_name='Metric', value_name='Score')
            
            # Plot 1: Grouped Bar Chart of All Metrics
            st.subheader("Performance Metrics Overview")
            fig = px.bar(melted_df, x='Metric', y='Score', color='Model', barmode='group',
                         title="Algorithm Comparison Across Key Metrics",
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(yaxis=dict(range=[0, 1]), plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Plot 2: Focus on F1 Score (The Deciding Factor)
            st.subheader("Focus: F1 Score (Balance of Precision & Recall)")
            f1_fig = px.bar(plot_df, x='Model', y='f1', text_auto='.3f', color='Model',
                            title="Primary Selection Criteria (F1 Score)",
                            color_discrete_sequence=['#00f2ff', '#d0bcff', '#ff6b6b'])
            f1_fig.update_layout(yaxis=dict(range=[0, 1]), showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(f1_fig, use_container_width=True)
            
            st.info("💡 **Why F1 Score?** In HR Attrition, data is highly imbalanced (most employees stay). Accuracy is misleading. F1 Score perfectly balances finding the actual leavers (Recall) without falsely flagging too many loyal employees (Precision).")
            
    else:
        st.warning("Training results data not found. Upload a dataset with 'Attrition' labels in the Batch Prediction tab to trigger the learning process and generate comparative graphs!")

