"""Синтетический датасет «отток учеников» (edtech-like) для демо DS-пайплайна."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def generate(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    branch = rng.integers(1, 16, n)
    tenure_months = rng.integers(1, 36, n)
    lessons_attended = rng.integers(0, 30, n)
    lessons_missed = rng.integers(0, 15, n)
    avg_homework_score = np.clip(rng.normal(74, 14, n), 15, 100)
    support_tickets = rng.poisson(1.4, n)
    payment_delay_days = np.clip(rng.exponential(4, n).astype(int), 0, 60)
    plan = rng.choice(["basic", "standard", "pro"], n, p=[0.4, 0.4, 0.2])
    channel = rng.choice(["organic", "ads", "referral"], n, p=[0.45, 0.35, 0.20])

    logit = (
        -0.4
        + 0.22 * lessons_missed
        - 0.11 * lessons_attended
        - 0.028 * avg_homework_score
        + 0.35 * support_tickets
        + 0.06 * payment_delay_days
        - 0.04 * tenure_months
        + np.where(plan == "basic", 0.7, 0.0)
        + np.where(plan == "pro", -0.45, 0.0)
        + np.where(channel == "ads", 0.35, 0.0)
        + np.where(channel == "referral", -0.25, 0.0)
        + rng.normal(0, 0.35, n)
    )
    p = 1 / (1 + np.exp(-logit))
    churned = (rng.random(n) < p).astype(int)

    df = pd.DataFrame(
        {
            "branch_id": branch,
            "tenure_months": tenure_months,
            "lessons_attended": lessons_attended,
            "lessons_missed": lessons_missed,
            "avg_homework_score": np.round(avg_homework_score, 1),
            "support_tickets": support_tickets,
            "payment_delay_days": payment_delay_days,
            "plan": plan,
            "channel": channel,
            "churned": churned,
        }
    )
    for col in ["avg_homework_score", "payment_delay_days"]:
        idx = rng.choice(n, size=120, replace=False)
        df.loc[idx, col] = np.nan
    return df


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    df = generate()
    path = DATA / "customers.csv"
    df.to_csv(path, index=False)
    print(f"saved {path} rows={len(df)} churn_rate={df.churned.mean():.3f}")


if __name__ == "__main__":
    main()
