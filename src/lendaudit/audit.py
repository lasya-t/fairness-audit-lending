"""Train approval models on the historical labels, then audit them by group against the true outcomes."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

MAX_DEFAULT_PROB = 0.20   # approve when the predicted chance of default is below this
MARGIN, LOSS = 0.15, 0.60  # share of the loan earned on a good loan, lost on a default


def features(df: pd.DataFrame, use_group: bool, use_region: bool) -> pd.DataFrame:
    X = pd.DataFrame({"log_income": np.log(df.income_k), "debt_ratio": df.debt_ratio,
                      "history_years": df.history_years, "loan_to_income": df.loan_k / df.income_k}, index=df.index)
    if use_region:
        for r in (2, 3, 4):
            X[f"region_{r}"] = (df.region == r).astype(float)
    if use_group:
        X["group_B"] = (df.group == "B").astype(float)
    return X


def split(df: pd.DataFrame, seed: int = 0):
    return train_test_split(df, test_size=0.4, random_state=seed, stratify=df.group)


def fit_logreg(X, y):
    return LogisticRegression(max_iter=2000).fit(X, y)


def approve_by_threshold(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1] < MAX_DEFAULT_PROB


def strategies(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Approval decisions on the test set for each way of building the model."""
    y = train.recorded_default
    out = {}
    for name, g, r in (("with group", True, True), ("drop group", False, True), ("drop group and region", False, False)):
        m = fit_logreg(features(train, g, r), y)
        out[name] = approve_by_threshold(m, features(test, g, r))
    # what the bank could do if its history were recorded correctly (not available in practice)
    m = fit_logreg(features(train, False, True), train.defaulted)
    out["true labels, drop group"] = approve_by_threshold(m, features(test, False, True))

    Xtr, Xte = features(train, False, True), features(test, False, True)
    base = fit_logreg(Xtr, y)
    out["group B threshold relaxed (equal opportunity)"] = equal_opportunity(base, train, test)
    # class_weight makes the 0.5 cut used by the reductions match the bank's 0.20 default threshold:
    # approve when P(repay) > 4 * P(default)
    weights = {True: 1.0, False: (1 - MAX_DEFAULT_PROB) / MAX_DEFAULT_PROB}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eg = ExponentiatedGradient(LogisticRegression(max_iter=2000, class_weight=weights),
                                   DemographicParity(difference_bound=0.02))
        eg.fit(Xtr, ~y, sensitive_features=train.group)
        out["reduction (demographic parity)"] = eg.predict(Xte, random_state=0).astype(bool)
        # fairlearn's own post-processing, which picks thresholds for balanced accuracy, not for this policy
        to = ThresholdOptimizer(estimator=fit_logreg(Xtr, ~y), constraints="true_positive_rate_parity",
                                objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
        to.fit(Xtr, ~y, sensitive_features=train.group)
        out["fairlearn ThresholdOptimizer"] = to.predict(Xte, sensitive_features=test.group, random_state=0).astype(bool)
    return out


def equal_opportunity(model, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Keep group A at the bank's threshold and move group B's until the share of (recorded) good payers
    approved is the same in both groups on the training data."""
    Xtr, Xte = features(train, False, True), features(test, False, True)
    p_tr, p_te = model.predict_proba(Xtr)[:, 1], model.predict_proba(Xte)[:, 1]
    good = ~train.recorded_default.to_numpy()
    a, b = (train.group == "A").to_numpy(), (train.group == "B").to_numpy()
    target = (p_tr[a & good] < MAX_DEFAULT_PROB).mean()
    thr_b = np.quantile(p_tr[b & good], target)
    is_b = (test.group == "B").to_numpy()
    return np.where(is_b, p_te < thr_b, p_te < MAX_DEFAULT_PROB)


def _good_approved(approved, good):
    return (approved & good).sum() / max(good.sum(), 1)


def report(test: pd.DataFrame, approved: np.ndarray, label: str = "defaulted") -> dict:
    """Group metrics, using `label` as the outcome (the truth by default)."""
    good = ~test[label].to_numpy()
    mf = MetricFrame(metrics={"approval_rate": selection_rate}, y_true=good, y_pred=approved,
                     sensitive_features=test.group)
    rate = mf.by_group["approval_rate"]
    goodA, goodB = (_good_approved(approved[(test.group == g).to_numpy()], good[(test.group == g).to_numpy()])
                    for g in ("A", "B"))
    bad = test.defaulted.to_numpy()
    profit = (test.loan_k.to_numpy() * np.where(bad, -LOSS, MARGIN))[approved].sum()
    return {"approved_A": round(rate["A"], 3), "approved_B": round(rate["B"], 3),
            "good_payers_approved_A": round(goodA, 3), "good_payers_approved_B": round(goodB, 3),
            "equal_opportunity_gap": round(goodA - goodB, 3),
            "default_rate_of_approved": round(float(bad[approved].mean()), 3),
            "profit_k": round(float(profit))}


def audit(df: pd.DataFrame) -> pd.DataFrame:
    train, test = split(df)
    return pd.DataFrame([{"model": k, **report(test, v)} for k, v in strategies(train, test).items()])
