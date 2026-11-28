#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[17]:


from pathlib import Path
import pandas as pd

CACHE = Path("../data/setA_full.pkl")

if CACHE.exists():
    data = pd.read_pickle(CACHE)
else:
    DATA_DIR = Path("../data/training_setA")
    frames = []
    for f in sorted(DATA_DIR.glob("*.psv")):
        df = pd.read_csv(f, sep="|")
        df["patient_id"] = f.stem
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data.to_pickle(CACHE)

print(data.shape)
data.head()


# In[3]:


data.to_pickle("../data/setA_full.pkl")
print("Saved")


# In[4]:


data.info()


# In[5]:


missing = data.isna().mean().sort_values(ascending=False) * 100
missing.round(1)


# In[6]:


per_patient = data.groupby("patient_id")["SepsisLabel"].max()
print(per_patient.value_counts())
print("Sepsis rate:", per_patient.mean().round(3))


# In[7]:


data.groupby("patient_id").size().describe()


# In[8]:


WINDOW = 8  # hours of data used as input

data["hour"] = data.groupby("patient_id").cumcount() + 1
early = data[data["hour"] <= WINDOW]

# exclude patients already septic inside the window (not an "early" prediction)
already = early.groupby("patient_id")["SepsisLabel"].max()
keep = already[already == 0].index
early = early[early["patient_id"].isin(keep)]

# label: does the patient ever develop sepsis later?
y = data.groupby("patient_id")["SepsisLabel"].max().loc[keep]

# features: min / max / mean / last of every vital and lab
feature_cols = [c for c in data.columns
                if c not in ["SepsisLabel", "patient_id", "hour", "ICULOS"]]
X = early.groupby("patient_id")[feature_cols].agg(["min", "max", "mean", "last"])
X.columns = ["_".join(col) for col in X.columns]
X = X.loc[y.index]

print(X.shape, "| sepsis rate:", y.mean().round(3))


# In[9]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(X_train.shape, X_test.shape)


# In[10]:


import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
model = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=neg / pos, random_state=42)
model.fit(X_train, y_train)

p = model.predict_proba(X_test)[:, 1]
print("AUROC:", round(roc_auc_score(y_test, p), 3))
print("AUPRC:", round(average_precision_score(y_test, p), 3),
      "| baseline (random):", round(y_test.mean(), 3))


# In[11]:


from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

logreg = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
logreg.fit(X_train, y_train)

p_lr = logreg.predict_proba(X_test)[:, 1]
print("LogReg AUROC:", round(roc_auc_score(y_test, p_lr), 3))
print("LogReg AUPRC:", round(average_precision_score(y_test, p_lr), 3))


# In[12]:


import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)
shap.plots.beeswarm(shap_values, max_display=15)


# In[13]:


from sklearn.calibration import calibration_curve

frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
plt.plot(mean_pred, frac_pos, marker="o", label="XGBoost")
plt.plot([0, 1], [0, 1], "--", label="Perfect")
plt.xlabel("Predicted risk")
plt.ylabel("Observed fraction with sepsis")
plt.legend()
plt.show()


# In[14]:


from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

base = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42)

cal_model = CalibratedClassifierCV(base, method="isotonic", cv=5)
cal_model.fit(X_train, y_train)
p_cal = cal_model.predict_proba(X_test)[:, 1]

print("AUROC:", round(roc_auc_score(y_test, p_cal), 3))
print("AUPRC:", round(average_precision_score(y_test, p_cal), 3))
print("Brier (weighted model):", round(brier_score_loss(y_test, p), 4))
print("Brier (calibrated):    ", round(brier_score_loss(y_test, p_cal), 4))

for probs, name in [(p, "Weighted XGBoost"), (p_cal, "Calibrated")]:
    fp, mp = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
    plt.plot(mp, fp, marker="o", label=name)
plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
plt.xlabel("Predicted risk")
plt.ylabel("Observed fraction with sepsis")
plt.legend()
plt.show()


# In[15]:


import os
import shap

os.makedirs("../reports/figures", exist_ok=True)

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.savefig("../reports/figures/shap_beeswarm.png", dpi=300, bbox_inches="tight")
plt.show()


# In[16]:


for probs, name in [(p, "Weighted XGBoost"), (p_cal, "Calibrated")]:
    fp, mp = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
    plt.plot(mp, fp, marker="o", label=name)
plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
plt.xlabel("Predicted risk")
plt.ylabel("Observed fraction with sepsis")
plt.legend()
plt.savefig("../reports/figures/calibration.png", dpi=300, bbox_inches="tight")
plt.show()


# In[ ]:




