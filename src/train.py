"""Predict which employees are at risk of leaving. Run: python -m src.train"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
# Constants and IDs carry no signal. Gender, age and marital status are
# protected traits: never use them to score people, only to audit the model.
DROP = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
PROTECTED = ["Gender", "Age", "MaritalStatus"]


def load():
    df = pd.read_csv(ROOT / "data" / "hr_attrition.csv", encoding="utf-8-sig")
    y = (df.pop("Attrition") == "Yes").astype(int)
    return df.drop(columns=DROP + PROTECTED), y, df[PROTECTED]


def build(model, X):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main():
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    X, y, protected = load()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)

    models = {
        "logistic_regression": LogisticRegression(max_iter=5000, C=0.1),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, random_state=SEED, n_jobs=2),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_auc = {n: cross_val_score(build(m, X), X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
              for n, m in models.items()}
    best = max(cv_auc, key=cv_auc.get)  # chosen on training data only
    pipe = build(models[best], X).fit(X_tr, y_tr)
    risk = pd.Series(pipe.predict_proba(X_te)[:, 1], index=X_te.index)

    # HR can only follow up with so many people: look at the riskiest 20%.
    top = risk.nlargest(int(round(len(risk) * 0.2))).index
    metrics = {
        "best_model": best,
        "cv_auc": {n: round(float(v), 3) for n, v in cv_auc.items()},
        "test_auc": round(float(roc_auc_score(y_te, risk)), 3),
        "test_avg_precision": round(float(average_precision_score(y_te, risk)), 3),
        "base_attrition_rate": round(float(y_te.mean()), 3),
        "top20_attrition_rate": round(float(y_te[top].mean()), 3),
        "top20_share_of_leavers_found": round(float(y_te[top].sum() / y_te.sum()), 3),
    }

    imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc",
                                 n_repeats=20, random_state=SEED)
    drivers = pd.Series(imp.importances_mean, index=X.columns).nlargest(10)
    metrics["top_drivers"] = drivers.index.tolist()
    drivers[::-1].plot.barh(figsize=(8, 5), color="#3b6ea8")
    plt.title("Top attrition drivers")
    plt.xlabel("Drop in test AUC when shuffled")
    plt.tight_layout()
    plt.savefig(out / "drivers.png", dpi=130)
    plt.close()

    rates = y.groupby(X["OverTime"]).mean() * 100
    rates.plot.bar(figsize=(5, 4), color="#c0604d", rot=0)
    plt.title("Attrition rate by overtime")
    plt.ylabel("% who left")
    plt.tight_layout()
    plt.savefig(out / "overtime.png", dpi=130)
    plt.close()

    audit = protected.loc[X_te.index].copy()
    audit["AgeGroup"] = pd.cut(audit["Age"], [0, 30, 45, 200], labels=["<=30", "31-45", "46+"])
    audit["flagged"] = audit.index.isin(top)
    audit["left"] = y_te
    rows = []
    for col in ["Gender", "AgeGroup", "MaritalStatus"]:
        for group, g in audit.groupby(col, observed=True):
            rows.append({"attribute": col, "group": group, "employees": len(g),
                         "actual_attrition": round(g["left"].mean(), 3),
                         "flag_rate": round(g["flagged"].mean(), 3)})
    pd.DataFrame(rows).to_csv(out / "fairness_audit.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(rates.round(1).to_string())
    return metrics


if __name__ == "__main__":
    main()
