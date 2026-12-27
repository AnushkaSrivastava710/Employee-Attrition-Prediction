import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json, joblib, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix, roc_curve)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

sns.set_style("whitegrid")



import sys
# Make sure to pass the CSV file path when running the script
if len(sys.argv) > 1:
    csv_path = sys.argv[1]
else:
    csv_path = "C:\\Users\\Administrator\\Downloads\\HR-Employee-Attrition.csv" # Default path

try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: Could not find the dataset at {csv_path}. Please provide the correct path as an argument.")
    sys.exit(1)

print(df.head())

print("Shape of dataset:", df.shape)
print("\nColumns:\n", df.columns.tolist())

df.info()


print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())
print("\nTarget distribution:\n", df['Attrition'].value_counts())


df = df.drop_duplicates()
useless_cols = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
df_clean = df.drop(columns=useless_cols)
df_clean["Attrition"] = df_clean["Attrition"].map({"Yes": 1, "No": 0})
print("Cleaned shape:", df_clean.shape)



plt.figure(figsize=(5,4))
sns.countplot(x=df["Attrition"], palette=["#4C72B0", "#DD8452"])
plt.title("Attrition Class Distribution")
plt.show()



fig, axes = plt.subplots(1, 3, figsize=(16,4))
sns.histplot(data=df, x="Age", hue="Attrition", multiple="stack", bins=20, ax=axes[0])
axes[0].set_title("Age Distribution")
sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", ax=axes[1])
axes[1].set_title("Monthly Income vs Attrition")
sns.countplot(data=df, x="OverTime", hue="Attrition", ax=axes[2])
axes[2].set_title("OverTime vs Attrition")
plt.tight_layout()
plt.show()



plt.figure(figsize=(14,11))
numeric_df = df_clean.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.show()



role_attr = df.groupby("JobRole")["Attrition"].apply(lambda s: (s=="Yes").mean()).sort_values()
plt.figure(figsize=(8,5))
role_attr.plot(kind="barh", color="#DD8452")
plt.xlabel("Attrition Rate")
plt.title("Attrition Rate by Job Role")
plt.show()




df_clean["TenureRatio"] = df_clean["YearsAtCompany"] / (df_clean["TotalWorkingYears"] + 1)
df_clean["IncomePerYearExp"] = df_clean["MonthlyIncome"] / (df_clean["TotalWorkingYears"] + 1)
df_clean["PromotionGap"] = df_clean["YearsAtCompany"] - df_clean["YearsSinceLastPromotion"]
df_clean["AvgSatisfaction"] = df_clean[["JobSatisfaction","EnvironmentSatisfaction",
                                         "RelationshipSatisfaction","WorkLifeBalance"]].mean(axis=1)

cat_cols = df_clean.select_dtypes(include="object").columns.tolist()
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le

X = df_clean.drop(columns=["Attrition"])
y = df_clean["Attrition"]
feature_names = X.columns.tolist()
print(len(feature_names), "features")



quick_rf = RandomForestClassifier(n_estimators=200, random_state=42)
quick_rf.fit(X, y)
importances = pd.Series(quick_rf.feature_importances_, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(8,8))
importances.head(15).plot(kind="barh")
plt.gca().invert_yaxis()
plt.title("Top 15 Feature Importances")
plt.show()
print("Top 10 Feature Importances:")
print(importances.head(10))



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Before SMOTE:", y_train.value_counts().to_dict())
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
print("After SMOTE:", pd.Series(y_train_bal).value_counts().to_dict())


results = {}
trained_models = {}

def evaluate_model(name, model, X_te, y_te):
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:,1]
    metrics = {
        "accuracy": accuracy_score(y_te, y_pred),
        "precision": precision_score(y_te, y_pred),
        "recall": recall_score(y_te, y_pred),
        "f1": f1_score(y_te, y_pred),
        "roc_auc": roc_auc_score(y_te, y_prob),
    }
    results[name] = metrics
    print(f"--- {name} ---")
    for k,v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(confusion_matrix(y_te, y_pred))
    return y_prob



    # Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_bal, y_train_bal)
trained_models["Logistic Regression"] = lr
prob_lr = evaluate_model("Logistic Regression", lr, X_test_scaled, y_test)



# Random Forest with GridSearchCV
rf_params = {"n_estimators":[200,300], "max_depth":[8,12,None], "min_samples_split":[2,5]}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42, class_weight="balanced"),
                        rf_params, cv=3, scoring="f1", n_jobs=-1)
rf_grid.fit(X_train_bal, y_train_bal)
rf = rf_grid.best_estimator_
trained_models["Random Forest"] = rf
print("Best params:", rf_grid.best_params_)
prob_rf = evaluate_model("Random Forest", rf, X_test_scaled, y_test)




# XGBoost
xgb_clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                             use_label_encoder=False, eval_metric="logloss", random_state=42)
xgb_clf.fit(X_train_bal, y_train_bal)
trained_models["XGBoost"] = xgb_clf
prob_xgb = evaluate_model("XGBoost", xgb_clf, X_test_scaled, y_test)





results_df = pd.DataFrame(results).T
print("Model Results:")
print(results_df)



plt.figure(figsize=(6,5))
for name, prob in [("Logistic Regression", prob_lr), ("Random Forest", prob_rf), ("XGBoost", prob_xgb)]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
plt.plot([0,1],[0,1],"k--",alpha=0.4)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison"); plt.legend()
plt.show()




results_df[["accuracy","precision","recall","f1","roc_auc"]].plot(kind="bar", figsize=(7,4))
plt.title("Model Metrics Comparison"); plt.xticks(rotation=0)
plt.show()




trained_models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "XGBoost": xgb_clf
}



best_name = results_df["f1"].idxmax()
best_model = trained_models[best_name]
print("Best model:", best_name)





import os
os.makedirs("../Model", exist_ok=True)
joblib.dump(best_model, "../Model/best_model.pkl")
joblib.dump(scaler, "../Model/scaler.pkl")
joblib.dump(label_encoders, "../Model/label_encoders.pkl")
with open("../Model/feature_names.json","w") as f:
    json.dump(feature_names, f)
with open("../Model/best_model_name.json","w") as f:
    json.dump({"best_model": best_name, "metrics": results[best_name]}, f, indent=2)
print("Saved all artifacts to ../Model")