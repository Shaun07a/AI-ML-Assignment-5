# ==========================================
# AI-ML Assignment 5
# Employee Attrition Prediction
# Decision Tree & Random Forest
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ----------------------------------------
# Task 1 : Data Understanding
# ----------------------------------------

df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("First Five Records\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nSummary Statistics:")
print(df.describe())

print("\nNumerical Features:")
print(df.select_dtypes(include=["number"]).columns.tolist())

print("\nCategorical Features:")
print(df.select_dtypes(include=["object", "string"]).columns.tolist())

print("\nTarget Variable:")
print("Attrition")

# ----------------------------------------
# Task 2 : Data Preprocessing
# ----------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# Remove EmployeeCount because it has only one unique value
if "EmployeeCount" in df.columns:
    df.drop("EmployeeCount", axis=1, inplace=True)

# Remove EmployeeNumber (unique identifier)
if "EmployeeNumber" in df.columns:
    df.drop("EmployeeNumber", axis=1, inplace=True)

# Remove Over18 (constant value)
if "Over18" in df.columns:
    df.drop("Over18", axis=1, inplace=True)

# Encode categorical columns
encoder = LabelEncoder()

categorical_cols = df.select_dtypes(include=["object", "string"]).columns

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col].astype(str))

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------------------
# Model 1 : Decision Tree
# ----------------------------------------

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

# ----------------------------------------
# Model 2 : Random Forest
# ----------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

# ----------------------------------------
# Evaluation Function
# ----------------------------------------

def evaluate_model(name, y_true, y_pred):

    print(f"\n========== {name} ==========\n")

    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1 Score :", f1_score(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    disp.plot(cmap="Blues")

    plt.title(f"{name} Confusion Matrix")

    plt.show()

evaluate_model("Decision Tree", y_test, dt_pred)

evaluate_model("Random Forest", y_test, rf_pred)

# ----------------------------------------
# Feature Importance
# ----------------------------------------

importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(ascending=False)

plt.figure(figsize=(10,6))

importance.head(10).plot(kind="bar")

plt.title("Top 10 Feature Importance - Random Forest")

plt.ylabel("Importance Score")

plt.tight_layout()

plt.show()