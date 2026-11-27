"""Checks behind the audit: where the gap comes from, and what an audit on recorded labels would say."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lendaudit.audit import approve_by_threshold, features, fit_logreg, report, split


def group_coefficient(df: pd.DataFrame) -> pd.DataFrame:
    """With the group as a feature, how much weight does the model put on it? Income, debt and history are
    in the model too, so with honest labels the group should carry nothing."""
    train, _ = split(df)
    rows = []
    for label in ("recorded_default", "defaulted"):
        m = fit_logreg(features(train, True, True), train[label])
        coef = dict(zip(features(train, True, True).columns, m.coef_[0]))
        rows.append({"trained_on": label, "group_B_coefficient": round(coef["group_B"], 3),
                     "odds_multiplier_for_B": round(float(np.exp(coef["group_B"])), 2)})
    return pd.DataFrame(rows)


def proxy_strength(df: pd.DataFrame) -> pd.DataFrame:
    """How well the remaining features predict the group once it is dropped."""
    train, test = split(df)
    rows = []
    for name, use_region in (("all features except group", True), ("without region either", False)):
        m = fit_logreg(features(train, False, use_region), train.group == "B")
        auc = roc_auc_score(test.group == "B", m.predict_proba(features(test, False, use_region))[:, 1])
        rows.append({"features": name, "auc_predicting_group": round(auc, 3)})
    return pd.DataFrame(rows)


def audit_with_recorded_labels(df: pd.DataFrame) -> pd.DataFrame:
    """The same decisions audited twice: against the labels the bank has, and against the truth. The
    misreports hit good payers at random, so approval rates of good payers barely move; what changes is how
    risky group B's approved loans look."""
    train, test = split(df)
    m = fit_logreg(features(train, False, True), train.recorded_default)
    approved = approve_by_threshold(m, features(test, False, True))
    rows = []
    for label in ("recorded_default", "defaulted"):
        r = report(test, approved, label)
        rows.append({"audited_against": label, "good_payers_approved_A": r["good_payers_approved_A"],
                     "good_payers_approved_B": r["good_payers_approved_B"],
                     "equal_opportunity_gap": r["equal_opportunity_gap"],
                     **{f"default_rate_of_approved_{g}": round(float(test[label][approved & (test.group == g)].mean()), 3)
                        for g in ("A", "B")}})
    return pd.DataFrame(rows)
