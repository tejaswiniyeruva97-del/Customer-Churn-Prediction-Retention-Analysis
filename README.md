# Customer-Churn-Prediction-Retention-Analysis

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from google.colab import files

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

print("Libraries imported successfully!")

# 2. UPLOAD AND LOAD DATASET
uploaded = files.upload()
file_name = next(iter(uploaded))
df = pd.read_csv(file_name)

print("\\nDataset loaded successfully!")
print("Original dataset shape:", df.shape)
display(df.head())

# 3. DATA INSPECTION
print("\\nDataset information:")
df.info()

print("\\nMissing values:")
print(df.isnull().sum())

print("\\nDuplicate records:", df.duplicated().sum())

print("\\nStatistical summary:")
display(df.describe(include="all"))

# 4. DATA CLEANING
# Remove customer ID because it is an identifier, not a useful predictor.
if "customerID" in df.columns:
    df.drop(columns=["customerID"], inplace=True)

# Convert TotalCharges to numeric if the column exists.
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

# Remove duplicate rows.
df.drop_duplicates(inplace=True)

# Fill missing numerical values with the median.
for column in df.select_dtypes(include=np.number).columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with the mode.
for column in df.select_dtypes(include="object").columns:
    if df[column].isnull().any():
        mode_values = df[column].mode()
        if not mode_values.empty:
            df[column] = df[column].fillna(mode_values.iloc[0])

print("\\nData cleaning completed!")
print("Cleaned dataset shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())

# Save cleaned data.
df.to_csv("cleaned_customer_churn.csv", index=False)
print("Cleaned dataset saved.")

# 5. EXPLORATORY DATA ANALYSIS (EDA)
if "Churn" not in df.columns:
    raise ValueError("The dataset must contain a 'Churn' target column.")

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

if "gender" in df.columns:
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="gender", hue="Churn")
    plt.title("Churn Based on Gender")
    plt.tight_layout()
    plt.show()

if "MonthlyCharges" in df.columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges vs Customer Churn")
    plt.tight_layout()
    plt.show()

if "Contract" in df.columns:
    plt.figure(figsize=(8, 4))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Customer Churn Based on Contract")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()

if "tenure" in df.columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="Churn", y="tenure")
    plt.title("Customer Tenure vs Churn")
    plt.tight_layout()
    plt.show()

# 6. FEATURE ENGINEERING AND TARGET ENCODING
# Convert Yes/No churn labels to 1/0.
if df["Churn"].dtype == "object":
    df["Churn"] = df["Churn"].astype(str).str.strip().map(
        {"Yes": 1, "No": 0}
    )

# Remove rows where the target could not be converted.
df = df.dropna(subset=["Churn"])
df["Churn"] = df["Churn"].astype(int)

X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

print("\\nNumerical features:", numeric_features)
print("Categorical features:", categorical_features)

# 7. PREPROCESSING
# Scale numerical columns and one-hot encode categorical columns.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# 8. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# 9. TRAIN THREE CLASSIFICATION MODELS
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

trained_models = {}

for model_name, classifier in models.items():
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)
    trained_models[model_name] = pipeline
    print(model_name, "trained successfully!")

# 10. MODEL COMPARISON
results = []

for model_name, model in trained_models.items():
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

comparison = pd.DataFrame(results)
print("\\nModel Comparison:")
display(comparison.round(3))

# Select the model with the highest ROC-AUC score.
best_model_name = comparison.sort_values(
    by="ROC-AUC", ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]
print("\\nSelected model based on ROC-AUC:", best_model_name)

# 11. CONFUSION MATRIX AND CLASSIFICATION REPORT
best_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - " + best_model_name)
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.tight_layout()
plt.show()

print("\\nClassification Report:")
print(classification_report(
    y_test, best_predictions, zero_division=0
))

# 12. ROC-AUC CURVE
plt.figure(figsize=(8, 6))

for model_name, model in trained_models.items():
    probabilities = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    auc_value = roc_auc_score(y_test, probabilities)

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_value:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.show()

# 13. FEATURE IMPORTANCE (RANDOM FOREST)
# Use the Random Forest pipeline for feature importance.
rf_model = trained_models["Random Forest"]

feature_names = rf_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance_values = rf_model.named_steps[
    "classifier"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
}).sort_values(by="Importance", ascending=False)

print("\\nTop 10 Important Features:")
display(feature_importance.head(10))

plt.figure(figsize=(10, 6))
sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)
plt.title("Top 10 Feature Importances - Random Forest")
plt.tight_layout()
plt.show()

# 14. CUSTOMER CHURN RISK PREDICTION FUNCTION
def predict_customer_churn(customer_data):
    customer_df = pd.DataFrame([customer_data])

    probability = best_model.predict_proba(customer_df)[0][1]
    prediction = best_model.predict(customer_df)[0]

    risk = "High Risk" if probability >= 0.5 else "Low Risk"

    print("\\nCustomer Churn Prediction:")
    print("Prediction:", "Yes" if prediction == 1 else "No")
    print("Churn Probability:", round(probability * 100, 2), "%")
    print("Risk Category:", risk)

    return {
        "prediction": int(prediction),
        "churn_probability": float(probability),
        "risk_category": risk
    }

# Demonstration using one existing customer record.
sample_customer = X.iloc[0].to_dict()
sample_result = predict_customer_churn(sample_customer)

# 15. SAVE THE TRAINED MODEL
joblib.dump(best_model, "customer_churn_model.pkl")
print("\\nTrained model saved as customer_churn_model.pkl")

# 16. DOWNLOAD OUTPUT FILES
print("\\nProject completed!")
print("Generated files:")
print("- cleaned_customer_churn.csv")
print("- customer_churn_model.pkl")

files.download("cleaned_customer_churn.csv")
files.download("customer_churn_model.pkl")
