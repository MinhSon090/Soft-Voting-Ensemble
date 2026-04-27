import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

# === 1. Load dataset ===
data = pd.read_csv("../uci_heart_disease_full.csv")

# === 2. Chọn target ===
target_column = data.columns[-1]
X = data.drop(target_column, axis=1)
y = data[target_column]

# === 3. Chia train/test ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === 4. Scale dữ liệu ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === 5. Train Gradient Boosting ===
model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, random_state=42)
model.fit(X_train_scaled, y_train)

# === 6. Dự đoán ===
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# === 7. Đánh giá ===
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

# === 8. In kết quả ===
print("\n==== Gradient Boosting Results ====")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)
print("AUC:", auc)

# === 9. Lưu model và scaler ===
joblib.dump(model, "gradient_boosting_model.pkl")
joblib.dump(scaler, "scaler.pkl")  # scaler dùng chung dataset
print("\n✔️ Saved: gradient_boosting_model.pkl and scaler.pkl")

# === 10. Xuất kết quả ra file Excel ===
results_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"],
    "Value": [accuracy, precision, recall, f1, auc]
})

results_df.to_excel("gradient_boosting_results.xlsx", index=False)
print("📁 File Excel saved: gradient_boosting_results.xlsx")

