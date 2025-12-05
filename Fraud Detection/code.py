# --------------------------------------------
# Project: Fraud Detection using ML
# Dataset: Credit Card Fraud Detection
# Author: K Manohar
# --------------------------------------------

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

# --------------------------------------------
# STEP 1: Load Dataset
# --------------------------------------------
# Download dataset from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
file_path = "creditcard.csv"  # Update path if needed
df = pd.read_csv(file_path)

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("\n--- First 5 Rows ---")
print(df.head())

# --------------------------------------------
# STEP 2: Data Summary
# --------------------------------------------
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum().sum(), "missing values found")

print("\n--- Class Distribution ---")
print(df['Class'].value_counts())

# Visualize class imbalance
plt.figure(figsize=(5,4))
sns.countplot(x='Class', data=df, palette='Set2')
plt.title("Fraud vs Non-Fraud Transaction Count")
plt.show()

# --------------------------------------------
# STEP 3: Feature Scaling
# --------------------------------------------
# 'Amount' and 'Time' columns are not standardized, so scale them
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
df['scaled_time'] = scaler.fit_transform(df[['Time']])
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# Rearrange columns for clarity
scaled_df = df[['scaled_time', 'scaled_amount'] + [col for col in df.columns if col not in ['scaled_time', 'scaled_amount']]]
print("\n✅ Feature scaling complete!")

# --------------------------------------------
# STEP 4: Train-Test Split
# --------------------------------------------
X = scaled_df.drop('Class', axis=1)
y = scaled_df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n✅ Data split complete!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------
# STEP 5: Train Machine Learning Models
# --------------------------------------------

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

# Decision Tree Classifier
tree_model = DecisionTreeClassifier(max_depth=5, random_state=42)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

# --------------------------------------------
# STEP 6: Evaluate Models
# --------------------------------------------
def evaluate_model(y_true, y_pred, model_name):
    print(f"\n===== {model_name} Evaluation =====")
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred), 4))
    print("Recall:", round(recall_score(y_true, y_pred), 4))
    print("F1 Score:", round(f1_score(y_true, y_pred), 4))
    print("ROC-AUC:", round(roc_auc_score(y_true, y_pred), 4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

# Evaluate both models
evaluate_model(y_test, y_pred_log, "Logistic Regression")
evaluate_model(y_test, y_pred_tree, "Decision Tree")

# --------------------------------------------
# STEP 7: Visualize Confusion Matrix
# --------------------------------------------
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
sns.heatmap(confusion_matrix(y_test, y_pred_log), annot=True, fmt='d', cmap='Greens')
plt.title("Logistic Regression Confusion Matrix")

plt.subplot(1,2,2)
sns.heatmap(confusion_matrix(y_test, y_pred_tree), annot=True, fmt='d', cmap='Blues')
plt.title("Decision Tree Confusion Matrix")

plt.tight_layout()
plt.show()

# --------------------------------------------
# STEP 8: Save Cleaned & Scaled Data
# --------------------------------------------
scaled_df.to_csv("Cleaned_CreditCard_Fraud.csv", index=False)
print("\n✅ Cleaned dataset saved as 'Cleaned_CreditCard_Fraud.csv'")
print("🎯 Project completed successfully!")
