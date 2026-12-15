"""Naive Bayes, Decision Tree and Logistic Regression — identical settings to the Colab notebook."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_utils import TARGET, feature_columns

SEED = 42
MODELS = ["Naive Bayes", "Decision Tree", "Logistic Regression"]


def make_target(df):
    median = float(df[TARGET].median())
    return (df[TARGET] > median).astype(int), median


@st.cache_data(show_spinner=False)
def fit_all(df):
    """Binary task: is Total Supply above its median? 70/30 stratified split, seed 42."""
    feats = feature_columns(df)
    y, median = make_target(df)
    X = df[feats]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    nb = GaussianNB().fit(X_tr, y_tr)
    dt = DecisionTreeClassifier(random_state=SEED).fit(X_tr, y_tr)
    lr = LogisticRegression(random_state=SEED, max_iter=1000).fit(X_tr_s, y_tr)
    fitted = {"Naive Bayes": (nb, X_te), "Decision Tree": (dt, X_te), "Logistic Regression": (lr, X_te_s)}

    res, rows = {}, []
    for name, (model, Xt) in fitted.items():
        pred = model.predict(Xt)
        score = model.predict_proba(Xt)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, score)
        fpr0, tpr0, _ = roc_curve(1 - y_te, 1 - score)       # one-vs-rest curve for class 0
        m = {"Accuracy": accuracy_score(y_te, pred),
             "Precision": precision_score(y_te, pred, zero_division=0),
             "Recall": recall_score(y_te, pred, zero_division=0),
             "F1-Score": f1_score(y_te, pred, zero_division=0)}
        rep = pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0,
                                                 target_names=["Below Median", "Above Median"])).T
        rep["support"] = rep["support"].astype(int)
        res[name] = {"metrics": m, "cm": confusion_matrix(y_te, pred), "report": rep.round(3),
                     "roc": (fpr, tpr, auc(fpr, tpr)), "roc0": (fpr0, tpr0, auc(fpr0, tpr0))}
        rows.append({"Algorithm": name, **m, "AUC": res[name]["roc"][2]})

    return {"features": feats, "median": median, "positive_rate": float(y.mean()), "n_train": len(X_tr), "n_test": len(X_te),
            "results": res, "comparison": pd.DataFrame(rows), "dt_importance": dt.feature_importances_,
            "lr_coef": lr.coef_[0], "models": {"nb": nb, "dt": dt, "lr": lr, "scaler": scaler}}


def score_record(fit, values):
    """Run one hypothetical record through all three models. Returns {name: (class, P(above median))}."""
    X = pd.DataFrame([values])[fit["features"]]
    m = fit["models"]
    out = {}
    for name, key in (("Naive Bayes", "nb"), ("Decision Tree", "dt")):
        p = float(m[key].predict_proba(X)[0, 1])
        out[name] = (int(p >= 0.5), p)
    p = float(m["lr"].predict_proba(m["scaler"].transform(X))[0, 1])
    out["Logistic Regression"] = (int(p >= 0.5), p)
    return out
