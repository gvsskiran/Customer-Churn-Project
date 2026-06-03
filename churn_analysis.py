import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================
# STEP 1: Load Data
# ============================================
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("✅ Data Loaded!")
print(df.head())
print("Shape:", df.shape)

# ============================================
# STEP 2: Data Cleaning
# ============================================
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop('customerID', axis=1, inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print("✅ Data Cleaned!")

# ============================================
# STEP 3: Encoding
# ============================================
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])
print("✅ Encoding Done!")

# ============================================
# STEP 4: EDA Visualizations
# ============================================
# Churn Count
sns.countplot(x='Churn', data=df, palette='Set2')
plt.title("Churn Distribution")
plt.show()

# Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

# Tenure vs Churn
sns.boxplot(x='Churn', y='tenure', data=df, palette='pastel')
plt.title("Tenure vs Churn")
plt.show()

# ============================================
# STEP 5: Model Training
# ============================================
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# XGBoost
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)

print("✅ Models Trained!")

# ============================================
# STEP 6: Evaluation
# ============================================
models = {
    "Logistic Regression": lr_pred,
    "Random Forest": rf_pred,
    "XGBoost": xgb_pred
}

for name, pred in models.items():
    print(f"\n📊 {name}")
    print(f"Accuracy: {accuracy_score(y_test, pred)*100:.2f}%")
    print(classification_report(y_test, pred))

# ============================================
# STEP 7: Confusion Matrix
# ============================================
fig, axes = plt.subplots(1, 3, figsize=(15,4))

for ax, (name, pred) in zip(axes, models.items()):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues')
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.show()

print("\n🎉 Project Complete!")