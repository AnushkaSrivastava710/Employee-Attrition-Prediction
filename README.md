## 🚀 Live Demo

[Click here to view Employee Attrition Prediction](https://mlmodel-b4etj5ybz4hjkvg8ilgryj.streamlit.app/)

# Employee Attrition Prediction Dashboard

This project is a comprehensive Machine Learning Dashboard built with **Streamlit** to predict employee attrition risk. It uses advanced predictive models to help HR professionals and managers identify employees who are at risk of leaving the company, enabling proactive retention strategies.

## Features

- **📊 Main Dashboard (Batch Prediction):** Upload your HR data (CSV) and get instant predictions for your entire workforce. It provides key performance indicators (Total Employees, Active Attrition Risk, Avg Tenure), alongside interactive Attrition Trend and Risk Distribution charts.
- **🧠 Continuous Learning:** If you upload data containing actual attrition outcomes, the system can merge it with its master dataset and dynamically retrain itself to stay up-to-date and improve its intelligence.
- **👤 Single Employee Prediction:** An interactive manual entry form that allows you to instantly gauge the attrition risk of a specific employee based on individual characteristics (Age, Income, Job Role, Satisfaction, etc.).
- **📉 Model Comparison:** Transparent view of the underlying machine learning models (Logistic Regression, Random Forest, XGBoost) and their evaluation metrics (Accuracy, Precision, Recall, F1 Score), showing exactly which model is active.

## Project Structure

- `app.py`: The main Streamlit application script containing the frontend UI, data processing, and visualization logic.
- `scripts/`: Contains python scripts used for automating ML tasks (e.g., `train_pipeline.py`).
- `attrition_model/`: Core module containing logic for the machine learning lifecycle.
- `Model/`: Directory containing serialized and saved artifacts (the active model, scalers, label encoders, and training results JSON).
- `requirements.txt`: Python package dependencies.
- `pyproject.toml`: Configuration for the Python project.

## Installation

1. **Clone the repository** (if applicable) and navigate to the project directory:
   ```bash
   cd "ml model"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

2. **Navigate to the web interface** (usually `http://localhost:8501`).
3. **Use the App:**
   - Go to the **Main Dashboard** tab and upload your CSV data to see batch predictions.
   - Use the **Single Employee Prediction** tab to input details for an individual.
   - Explore the **Model Training Results** to understand how the predictive model was evaluated.

## Technologies Used

- **Python** (Data processing and ML)
- **Streamlit** (Web application framework)
- **Pandas & NumPy** (Data manipulation)
- **Scikit-Learn & XGBoost** (Machine Learning Algorithms)
- **Plotly** (Interactive data visualizations)
- **Joblib** (Model serialization)
