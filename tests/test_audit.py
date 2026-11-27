import warnings

import numpy as np
import pytest

from lendaudit import experiments as ex
from lendaudit.audit import audit, report, split
from lendaudit.data import MISREPORT_B, applicants

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def df():
    return applicants(12_000, seed=4)


def test_misreports_only_touch_group_b_good_loans(df):
    a = df[df.group == "A"]
    assert (a.recorded_default == a.defaulted).all()
    b_good = df[(df.group == "B") & ~df.defaulted]
    assert b_good.recorded_default.mean() == pytest.approx(MISREPORT_B, abs=0.02)


def test_report_counts_approvals_and_profit(df):
    _, test = split(df)
    none = report(test, np.zeros(len(test), bool))
    assert none["approved_A"] == 0 and none["profit_k"] == 0


def test_dropping_the_group_narrows_but_does_not_close_the_gap(df):
    t = audit(df).set_index("model")
    assert t.loc["drop group", "equal_opportunity_gap"] < t.loc["with group", "equal_opportunity_gap"]
    assert t.loc["drop group", "equal_opportunity_gap"] > 0.1


def test_mitigations_bring_the_gap_near_zero(df):
    t = audit(df).set_index("model")
    for m in ("group B threshold relaxed (equal opportunity)", "reduction (demographic parity)"):
        assert abs(t.loc[m, "equal_opportunity_gap"]) < 0.06


def test_group_weight_comes_from_the_labels(df):
    c = ex.group_coefficient(df).set_index("trained_on")
    # on honest labels the coefficient is noise around zero, and noisy because region overlaps with group
    # (it reached 0.24 on one seed of six), so compare the two fits rather than pin the honest one to zero
    gap = c.loc["recorded_default", "group_B_coefficient"] - c.loc["defaulted", "group_B_coefficient"]
    assert gap > 0.3


def test_bank_overstates_risk_of_approved_b_loans(df):
    t = ex.audit_with_recorded_labels(df).set_index("audited_against")
    assert t.loc["recorded_default", "default_rate_of_approved_B"] > 2 * t.loc["defaulted", "default_rate_of_approved_B"]
