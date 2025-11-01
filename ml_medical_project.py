# ml_medical_project.py
# Core reproducible script to load breast cancer dataset and evaluate models.
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve

data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
lr = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

for name, model, X_t, X_te in [("LogisticRegression", lr, X_train, X_test), ("RandomForest", rf, X_train, X_test)]:
    if name == "LogisticRegression":
        preds = model.predict(X_test_s)
        probs = model.predict_proba(X_test_s)[:,1]
    else:
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:,1]
    print(name)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    print("AUC:", roc_auc_score(y_test, probs))
