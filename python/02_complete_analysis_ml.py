
# ============================================================
# BANK CUSTOMER CHURN INTELLIGENCE PLATFORM
# Module: Data Analysis + Machine Learning
# ============================================================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Bank_Churn.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"
MODEL_DIR = OUTPUT_DIR / "models"

for folder in [CHART_DIR, REPORT_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("\n========== BANK CUSTOMER CHURN PROJECT ==========\n")

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ------------------------------------------------------------
# 3. DATA INSPECTION
# ------------------------------------------------------------

print("\n========== DATA INSPECTION ==========")

print("\nFirst five records:")
print(df.head())

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

print("\nDuplicate Customer IDs:",
      df["CustomerId"].duplicated().sum())

# ------------------------------------------------------------
# 4. OVERALL CHURN ANALYSIS
# ------------------------------------------------------------

total_customers = len(df)
churned_customers = int(df["Exited"].sum())
retained_customers = total_customers - churned_customers

churn_rate = (churned_customers / total_customers) * 100

print("\n========== OVERALL CHURN ==========")
print("Total customers:", total_customers)
print("Churned customers:", churned_customers)
print("Retained customers:", retained_customers)
print("Churn rate:", round(churn_rate, 2), "%")

# ------------------------------------------------------------
# 5. COUNTRY-WISE ANALYSIS
# ------------------------------------------------------------

country_analysis = df.groupby("Geography").agg(
    Total_Customers=("Exited", "count"),
    Churned_Customers=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)

country_analysis["Churn_Rate"] *= 100

print("\n========== COUNTRY ANALYSIS ==========")
print(country_analysis.round(2))

# ------------------------------------------------------------
# 6. AGE-WISE ANALYSIS
# ------------------------------------------------------------

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[17, 30, 45, 60, 100],
    labels=["Young", "Adult", "Middle-aged", "Senior"]
)

age_analysis = df.groupby(
    "Age_Group", observed=False
).agg(
    Total_Customers=("Exited", "count"),
    Churned_Customers=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)

age_analysis["Churn_Rate"] *= 100

print("\n========== AGE ANALYSIS ==========")
print(age_analysis.round(2))

# ------------------------------------------------------------
# 7. GENDER-WISE ANALYSIS
# ------------------------------------------------------------

gender_analysis = df.groupby("Gender").agg(
    Total_Customers=("Exited", "count"),
    Churned_Customers=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)

gender_analysis["Churn_Rate"] *= 100

print("\n========== GENDER ANALYSIS ==========")
print(gender_analysis.round(2))

# ------------------------------------------------------------
# 8. ACTIVE VS INACTIVE CUSTOMER ANALYSIS
# ------------------------------------------------------------

activity_analysis = df.groupby("IsActiveMember").agg(
    Total_Customers=("Exited", "count"),
    Churned_Customers=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)

activity_analysis["Churn_Rate"] *= 100

activity_analysis.index = activity_analysis.index.map({
    0: "Inactive",
    1: "Active"
})

print("\n========== CUSTOMER ACTIVITY ANALYSIS ==========")
print(activity_analysis.round(2))

# ------------------------------------------------------------
# 9. PRODUCT-WISE ANALYSIS
# ------------------------------------------------------------

product_analysis = df.groupby("NumOfProducts").agg(
    Total_Customers=("Exited", "count"),
    Churned_Customers=("Exited", "sum"),
    Churn_Rate=("Exited", "mean")
)

product_analysis["Churn_Rate"] *= 100

print("\n========== PRODUCT ANALYSIS ==========")
print(product_analysis.round(2))

# ------------------------------------------------------------
# 10. CREATE CHARTS
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")


def create_bar_chart(data, title, xlabel, ylabel, filename):

    ax = data.plot(kind="bar", figsize=(9, 5))

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=0)

    for bar in ax.patches:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=300)
    plt.close()


create_bar_chart(
    country_analysis["Churn_Rate"],
    "Customer Churn Rate by Country",
    "Country",
    "Churn Rate (%)",
    "country_churn.png"
)

create_bar_chart(
    age_analysis["Churn_Rate"],
    "Customer Churn Rate by Age Group",
    "Age Group",
    "Churn Rate (%)",
    "age_churn.png"
)

create_bar_chart(
    gender_analysis["Churn_Rate"],
    "Customer Churn Rate by Gender",
    "Gender",
    "Churn Rate (%)",
    "gender_churn.png"
)

create_bar_chart(
    activity_analysis["Churn_Rate"],
    "Customer Churn Rate by Activity",
    "Activity",
    "Churn Rate (%)",
    "activity_churn.png"
)

print("\nCharts saved successfully!")

# ------------------------------------------------------------
# 11. PREPARE DATA FOR MACHINE LEARNING
# ------------------------------------------------------------

# Remove identifiers and personal names.
# Age_Group is excluded because Age already represents age.

X = df.drop(
    columns=["CustomerId", "Surname", "Exited", "Age_Group"]
)

y = df["Exited"]

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# Preprocessing for numeric columns
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Preprocessing for categorical columns
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== MACHINE LEARNING ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ------------------------------------------------------------
# 12. TRAIN AND COMPARE MODELS
# ------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

model_results = {}
trained_pipelines = {}

for model_name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    print(f"\nTraining {model_name}...")

    # Compare models using cross-validation on training data
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=3,
        scoring="roc_auc",
        n_jobs=-1
    )

    pipeline.fit(X_train, y_train)

    model_results[model_name] = cv_scores.mean()
    trained_pipelines[model_name] = pipeline

    print("Cross-validation ROC-AUC:", round(cv_scores.mean(), 4))

# Select the model with the highest average CV ROC-AUC
best_model_name = max(model_results, key=model_results.get)
best_model = trained_pipelines[best_model_name]

print("\nBest model:", best_model_name)

# ------------------------------------------------------------
# 13. FINAL MODEL EVALUATION
# ------------------------------------------------------------

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

metrics = {
    "Best Model": best_model_name,
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1 Score": f1_score(y_test, y_pred, zero_division=0),
    "ROC AUC": roc_auc_score(y_test, y_prob)
}

print("\n========== FINAL MODEL RESULTS ==========")

for metric, value in metrics.items():
    if isinstance(value, (float, np.floating)):
        print(metric + ":", round(float(value), 4))
    else:
        print(metric + ":", value)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ------------------------------------------------------------
# 14. SAVE MODEL EVALUATION CHARTS
# ------------------------------------------------------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Retained", "Churned"],
    cmap="Blues"
)

plt.title("Churn Prediction - Confusion Matrix")
plt.tight_layout()
plt.savefig(CHART_DIR / "confusion_matrix.png", dpi=300)
plt.close()

RocCurveDisplay.from_predictions(y_test, y_prob)

plt.title("Churn Prediction - ROC Curve")
plt.tight_layout()
plt.savefig(CHART_DIR / "roc_curve.png", dpi=300)
plt.close()

# ------------------------------------------------------------
# 15. SAVE MODEL AND RESULTS
# ------------------------------------------------------------

joblib.dump(
    best_model,
    MODEL_DIR / "best_churn_model.joblib"
)

with open(REPORT_DIR / "model_metrics.json", "w") as file:
    json.dump(
        {key: float(value) if isinstance(value, (float, np.floating))
         else value for key, value in metrics.items()},
        file,
        indent=4
    )

pd.DataFrame(
    classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
).transpose().to_csv(
    REPORT_DIR / "classification_report.csv"
)

# Export data and analysis tables
df.to_csv(REPORT_DIR / "cleaned_customer_data.csv", index=False)

with pd.ExcelWriter(
    REPORT_DIR / "churn_analysis_report.xlsx"
) as writer:

    country_analysis.to_excel(writer, sheet_name="Country Analysis")
    age_analysis.to_excel(writer, sheet_name="Age Analysis")
    gender_analysis.to_excel(writer, sheet_name="Gender Analysis")
    activity_analysis.to_excel(writer, sheet_name="Activity Analysis")
    product_analysis.to_excel(writer, sheet_name="Product Analysis")
    pd.DataFrame([metrics]).to_excel(
        writer, sheet_name="Model Metrics", index=False
    )

print("\n========== PROJECT OUTPUTS ==========")
print("Charts:", CHART_DIR)
print("Reports:", REPORT_DIR)
print("Model:", MODEL_DIR / "best_churn_model.joblib")

print("\nANALYSIS AND MACHINE LEARNING COMPLETED!")
