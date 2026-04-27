# svm_train.py
import os, sys, zipfile
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.inspection import permutation_importance

DATA = "../uci_heart_disease_full.csv"
RS = 42
TEST_SIZE = 0.2
OUTDIR = "artifacts/svm"
os.makedirs(OUTDIR, exist_ok=True)
PLOTS = os.path.join(OUTDIR, "plots"); os.makedirs(PLOTS, exist_ok=True)

if not os.path.exists(DATA):
    print("Missing data file:", DATA); sys.exit(1)
df = pd.read_csv(DATA).dropna()
if "target" not in df.columns:
    raise ValueError("CSV phải có cột 'target'")

y = df["target"]
X = df.drop(columns=["target"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RS)

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
scaler = StandardScaler()
X_train_s = X_train.copy(); X_test_s = X_test.copy()
X_train_s[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_s[num_cols] = scaler.transform(X_test[num_cols])

# Train SVM
model = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RS)
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
y_proba = model.predict_proba(X_test_s)[:,1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_proba)

# Save metrics + model + scaler
metrics = pd.DataFrame([{"model":"svm_rbf","accuracy":accuracy,"precision":precision,"recall":recall,"f1":f1,"auc":auc}])
metrics.to_excel(os.path.join(OUTDIR,"metrics.xlsx"), index=False)
joblib.dump(model, os.path.join(OUTDIR,"svm_model.pkl"))
joblib.dump(scaler, os.path.join(OUTDIR,"scaler.pkl"))

# Plots
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(); plt.plot(fpr,tpr); plt.plot([0,1],[0,1],'--'); plt.title(f"ROC - SVM RBF (AUC={auc:.4f})")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.savefig(os.path.join(PLOTS,"roc_svm.png")); plt.close()

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4,3)); sns.heatmap(cm, annot=True, fmt="d"); plt.title("Confusion Matrix - SVM"); plt.savefig(os.path.join(PLOTS,"cm_svm.png")); plt.close()

# Permutation importance (SVM doesn't have coef_ for RBF -> use permutation)
perm = permutation_importance(model, X_test_s, y_test, n_repeats=20, random_state=RS, n_jobs=-1)
perm_df = pd.DataFrame({"feature": X_test_s.columns, "importance": perm.importances_mean}).sort_values("importance", ascending=False)
perm_df.to_csv(os.path.join(OUTDIR,"perm_importance.csv"), index=False)
plt.figure(figsize=(8, max(4, len(perm_df)*0.3)))
sns.barplot(x="importance", y="feature", data=perm_df)
plt.title("Permutation importance - SVM RBF"); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,"perm_importance_svm.png")); plt.close()

# Zip
zipf = os.path.join("artifacts","svm_artifacts.zip")
with zipfile.ZipFile(zipf, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUTDIR):
        for f in files:
            z.write(os.path.join(root,f), arcname=os.path.relpath(os.path.join(root,f), "artifacts"))

print("Saved artifacts to:", OUTDIR)
print("Zipped artifacts to:", zipf)
print(metrics.to_string(index=False))
