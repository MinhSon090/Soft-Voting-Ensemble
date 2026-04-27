import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

# === 1. Load dataset ===
data = pd.read_csv("../uci_heart_disease_full.csv")

# === 2. Chọn target ===
target_column = data.columns[-1]
X = data.drop(target_column, axis=1)
y = data[target_column]

# === 3. Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === 4. Scaling ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === 5. XGBoost Model ===
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train_scaled, y_train)

# === 6. Predict ===
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# === 7. Evaluation Metrics ===
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

# === 8. Print Results ===
print("\n==== XGBoost Results ====")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)
print("AUC:", auc)

# === 9. Save Model and Scaler ===
joblib.dump(model, "xgboost_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n✔️ Saved: xgboost_model.pkl and scaler.pkl")

# === 10. Save Metrics to Excel ===
results_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"],
    "Value": [accuracy, precision, recall, f1, auc]
})

results_df.to_excel("xgboost_results.xlsx", index=False)
print("📁 Excel file saved: xgboost_results.xlsx")

