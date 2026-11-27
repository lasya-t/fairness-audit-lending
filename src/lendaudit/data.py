"""Loan applicants with a protected group, a proxy for it, and two kinds of label.

- `defaulted` is the truth: it depends on income, debt and credit history, never on the group.
- `recorded_default` is what the historical data says. A past servicer wrongly reported 12% of group B's
  good loans as defaults (a known kind of reporting error). Models are trained on this label, the way
  they would be in practice, and judged against the truth.

Group B also has lower incomes on average, so its true default rate is higher. That is a real
difference, not a labelling error. And 80% of group B lives in regions 3–4, so region is a proxy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["income_k", "debt_ratio", "history_years", "loan_k", "region"]
MISREPORT_B = 0.12


def applicants(n: int = 30_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = np.where(rng.random(n) < 0.3, "B", "A")
    b = group == "B"
    income = np.exp(rng.normal(np.where(b, 3.85, 4.05), 0.45))  # thousands per year
    debt = rng.beta(2, 5, n) + np.where(b, 0.03, 0.0)
    history = rng.gamma(np.where(b, 3.0, 3.6), 2.5)
    loan = (income * rng.uniform(0.1, 0.5, n)).round(1)
    region = np.where(b, rng.choice([1, 2, 3, 4], n, p=[.1, .1, .4, .4]), rng.choice([1, 2, 3, 4], n, p=[.35, .35, .15, .15]))
    z = -0.8 - 1.6 * np.log(income / 50) + 3.2 * (debt - 0.3) - 0.12 * history + 1.2 * (loan / income - 0.3)
    defaulted = rng.random(n) < 1 / (1 + np.exp(-z))
    recorded = defaulted | (b & ~defaulted & (rng.random(n) < MISREPORT_B))
    return pd.DataFrame({"group": group, "income_k": income.round(1), "debt_ratio": debt.round(3),
                         "history_years": history.round(1), "loan_k": loan, "region": region,
                         "defaulted": defaulted, "recorded_default": recorded})
