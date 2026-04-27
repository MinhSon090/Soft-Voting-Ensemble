# adaboost_train.py
import os, sys, zipfile
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

DATA = "../uci_heart_disease_full.csv"
RS = 42
TEST_SIZE = 0.2
OUTDIR = "artifacts/adaboost"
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

model = AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=RS)
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
y_proba = model.predict_proba(X_test_s)[:,1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_proba)

# Save metrics + model + scaler
metrics = pd.DataFrame([{"model":"adaboost","accuracy":accuracy,"precision":precision,"recall":recall,"f1":f1,"auc":auc}])
metrics.to_excel(os.path.join(OUTDIR,"metrics.xlsx"), index=False)
joblib.dump(model, os.path.join(OUTDIR,"adaboost_model.pkl"))
joblib.dump(scaler, os.path.join(OUTDIR,"scaler.pkl"))

# ROC & CM
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(); plt.plot(fpr,tpr); plt.plot([0,1],[0,1],'--'); plt.title(f"ROC - AdaBoost (AUC={auc:.4f})"); plt.savefig(os.path.join(PLOTS,"roc_adaboost.png")); plt.close()
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4,3)); sns.heatmap(cm, annot=True, fmt="d"); plt.title("Confusion Matrix - AdaBoost"); plt.savefig(os.path.join(PLOTS,"cm_adaboost.png")); plt.close()

# Feature importance (AdaBoost has feature_importances_ via base estimators)
if hasattr(model, "feature_importances_"):
    fi = pd.DataFrame({"feature": X_train_s.columns, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    fi.to_csv(os.path.join(OUTDIR,"feature_importance.csv"), index=False)
    plt.figure(figsize=(8,max(4,len(fi)*0.3)))
    sns.barplot(x="importance", y="feature", data=fi)
    plt.title("Feature importance - AdaBoost"); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,"feature_importance_adaboost.png")); plt.close()

# Zip
zipf = os.path.join("artifacts","adaboost_artifacts.zip")
with zipfile.ZipFile(zipf, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUTDIR):
        for f in files:
            z.write(os.path.join(root,f), arcname=os.path.relpath(os.path.join(root,f), "artifacts"))

print("Saved artifacts to:", OUTDIR)
print("Zipped artifacts to:", zipf)
print(metrics.to_string(index=False))
