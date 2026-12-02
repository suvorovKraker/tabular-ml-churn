"""Инференс: читает CSV без целевой колонки, пишет вероятность оттока."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CAT_COLS = ["plan", "channel"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict churn probability")
    parser.add_argument("--input", required=True, help="CSV with feature columns")
    parser.add_argument("--output", default=str(ART / "predictions.csv"))
    args = parser.parse_args()

    model = CatBoostClassifier()
    model.load_model(str(ART / "catboost_model.cbm"))
    medians = json.loads((ART / "impute_medians.json").read_text(encoding="utf-8"))
    thr = json.loads((ART / "threshold.json").read_text(encoding="utf-8"))["catboost"]

    df = pd.read_csv(args.input)
    for c, m in medians.items():
        if c in df.columns:
            df[c] = df[c].fillna(m)
    for c in CAT_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("unknown").astype(str)

    # порядок признаков как при обучении
    features = list(model.feature_names_)
    X = df[features]
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_proba"] = proba.round(4)
    out["churn_pred"] = (proba >= thr).astype(int)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"saved {args.output} threshold={thr:.3f}")


if __name__ == "__main__":
    main()
