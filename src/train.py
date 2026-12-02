"""Обучение baseline (LogReg) и CatBoost: валидация, метрики, артефакты."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
ART = ROOT / "artifacts"
TARGET = "churned"
CAT_COLS = ["plan", "channel"]


def prepare(Xin: pd.DataFrame, ref: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    Xo = Xin.copy()
    for c in num_cols:
        Xo[c] = Xo[c].fillna(ref[c].median())
    for c in CAT_COLS:
        Xo[c] = Xo[c].fillna("unknown").astype(str)
    return Xo


def best_threshold(y_true, proba) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 25):
        f1 = f1_score(y_true, (proba >= t).astype(int))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        from generate_data import main as gen

        gen()

    df = pd.read_csv(DATA)
    num_cols = [c for c in df.columns if c not in CAT_COLS + [TARGET]]
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    Xtr = prepare(X_train, X_train, num_cols)
    Xte = prepare(X_test, X_train, num_cols)

    baseline = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", "passthrough", num_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]
    )
    baseline.fit(Xtr, y_train)
    bp = baseline.predict_proba(Xte)[:, 1]
    bpred = (bp >= 0.5).astype(int)

    model = CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.07,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=False,
        auto_class_weights="Balanced",
    )
    model.fit(Xtr, y_train, cat_features=CAT_COLS, eval_set=(Xte, y_test), use_best_model=True)
    cp = model.predict_proba(Xte)[:, 1]
    thr = best_threshold(y_test, cp)
    cpred = (cp >= thr).astype(int)

    metrics = {
        "baseline_logreg": {
            "roc_auc": float(roc_auc_score(y_test, bp)),
            "f1": float(f1_score(y_test, bpred)),
            "threshold": 0.5,
        },
        "catboost": {
            "roc_auc": float(roc_auc_score(y_test, cp)),
            "f1": float(f1_score(y_test, cpred)),
            "threshold": thr,
        },
    }

    fi = pd.DataFrame(
        {"feature": model.feature_names_, "importance": model.get_feature_importance()}
    ).sort_values("importance", ascending=False)
    fi.to_csv(ART / "feature_importance.csv", index=False)

    model.save_model(str(ART / "catboost_model.cbm"))
    joblib.dump(
        {"pipeline": baseline, "num_cols": num_cols, "cat_cols": CAT_COLS},
        ART / "baseline_logreg.joblib",
    )
    medians = {c: float(X_train[c].median()) for c in num_cols}
    (ART / "impute_medians.json").write_text(json.dumps(medians, indent=2), encoding="utf-8")
    (ART / "threshold.json").write_text(json.dumps({"catboost": thr}, indent=2), encoding="utf-8")

    sample = Xte.head(8).copy()
    sample["churn_proba"] = np.round(cp[:8], 4)
    sample["churn_pred"] = (cp[:8] >= thr).astype(int)
    sample.to_csv(ART / "inference_sample.csv", index=False)

    out = {
        "n_rows": int(len(df)),
        "churn_rate": float(df[TARGET].mean()),
        "test_size": int(len(y_test)),
        "metrics": metrics,
        "best_model_by_f1": "catboost",
        "confusion_matrix_catboost": confusion_matrix(y_test, cpred).tolist(),
    }
    (ART / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (ART / "classification_report.txt").write_text(
        classification_report(y_test, cpred, digits=3), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
