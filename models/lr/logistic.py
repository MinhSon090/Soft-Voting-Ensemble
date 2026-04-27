# logreg_train.py
import os, sys, zipfile
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.inspection import permutation_importance

# Config
DATA = "../uci_heart_disease_full.csv"
RS = 42
TEST_SIZE = 0.2
OUTDIR = "artifacts/logreg"
os.makedirs(OUTDIR, exist_ok=True)
PLOTS = os.path.join(OUTDIR, "plots"); os.makedirs(PLOTS, exist_ok=True)

# Load
if not os.path.exists(DATA):
    print("Missing data file:", DATA); sys.exit(1)
df = pd.read_csv(DATA).dropna()
if "target" not in df.columns:
    raise ValueError("CSV phải có cột 'target'")

y = df["target"]
X = df.drop(columns=["target"])

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RS)

# Scale (keep columns)
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
scaler = StandardScaler()
X_train_s = X_train.copy(); X_test_s = X_test.copy()
X_train_s[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_s[num_cols] = scaler.transform(X_test[num_cols])

# Train
model = LogisticRegression(max_iter=2000, solver="liblinear", random_state=RS)
model.fit(X_train_s, y_train)

# Predict & metrics
y_pred = model.predict(X_test_s)
y_proba = model.predict_proba(X_test_s)[:,1]
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_proba)

# Save metrics to xlsx
metrics = pd.DataFrame([{
    "model":"logistic_regression",
    "accuracy":accuracy,
    "precision":precision,
    "recall":recall,
    "f1":f1,
    "auc":auc
}])
metrics.to_excel(os.path.join(OUTDIR, "metrics.xlsx"), index=False)

# Save model + scaler (pkl)
joblib.dump(model, os.path.join(OUTDIR, "logreg_model.pkl"))
joblib.dump(scaler, os.path.join(OUTDIR, "scaler.pkl"))

# ROC plot
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(); plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--'); plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title(f"ROC - Logistic Regression (AUC={auc:.4f})")
plt.savefig(os.path.join(PLOTS, "roc_logreg.png")); plt.close()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.savefig(os.path.join(PLOTS, "cm_logreg.png")); plt.close()

# Feature importance via coefficients -> absolute coefficient magnitude
feat_imp = pd.DataFrame({
    "feature": X_train_s.columns,
    "coefficient": model.coef_[0]
})
feat_imp["abs_coef"] = feat_imp["coefficient"].abs()
feat_imp = feat_imp.sort_values("abs_coef", ascending=False)
feat_imp.to_csv(os.path.join(OUTDIR, "feature_importance.csv"), index=False)

# Plot feature importance
plt.figure(figsize=(8, max(4, len(feat_imp)*0.3)))
sns.barplot(x="abs_coef", y="feature", data=feat_imp)
plt.title("Feature importance (|coef|) - LogisticRegression")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "feature_importance_logreg.png")); plt.close()

# Also compute permutation importance (robust)
perm = permutation_importance(model, X_test_s, y_test, n_repeats=20, random_state=RS, n_jobs=-1)
perm_df = pd.DataFrame({"feature": X_test_s.columns, "importance": perm.importances_mean})
perm_df = perm_df.sort_values("importance", ascending=False)
perm_df.to_csv(os.path.join(OUTDIR, "perm_importance.csv"), index=False)
plt.figure(figsize=(8, max(4, len(perm_df)*0.3)))
sns.barplot(x="importance", y="feature", data=perm_df)
plt.title("Permutation importance - LogisticRegression")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "perm_importance_logreg.png")); plt.close()

# Zip artifacts
zipf = os.path.join("artifacts", "logreg_artifacts.zip")
with zipfile.ZipFile(zipf, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUTDIR):
        for f in files:
            z.write(os.path.join(root, f), arcname=os.path.relpath(os.path.join(root, f), "artifacts"))

print("Saved artifacts to:", OUTDIR)
print("Zipped artifacts to:", zipf)
print(metrics.to_string(index=False))
