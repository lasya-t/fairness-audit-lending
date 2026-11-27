# fairness-audit-lending

A fairness audit of a loan-approval model with [fairlearn](https://fairlearn.org), on simulated data where
the truth is known. That makes it possible to separate a model treating a group unfairly from a group really
being riskier, and both from the training labels themselves being wrong.

## The data

30,000 applicants, 30% in group B. Three things are planted:

- **A real difference.** Group B has lower incomes on average, so its true default rate is higher: 20.9% vs
  14.4%. Default depends only on income, debt, credit history and loan size, never on the group itself.
- **Biased labels.** A past servicer wrongly reported 12% of group B's *good* loans as defaults. The
  history says group B defaults 30.6% of the time. Models are trained on this recorded history, as they
  would be in practice, and judged against the truth.
- **A proxy.** 80% of group B lives in regions 3–4, against 30% of group A.

The bank approves an application when the predicted chance of default is under 20%. Profit counts 15% of the
loan for a good loan and −60% for a default.

## Results

`python -m lendaudit` (with `PYTHONPATH=src`). Test set, all judged against the true outcomes:

| model | approved A | approved B | good payers approved A | good payers approved B | equal-opportunity gap | defaults among approved | profit ($k) |
|---|---|---|---|---|---|---|---|
| with group | 0.766 | 0.308 | 0.813 | 0.369 | **0.444** | 0.084 | 14,899 |
| drop group | 0.701 | 0.439 | 0.750 | 0.520 | 0.230 | 0.078 | 15,259 |
| drop group and region | 0.688 | 0.476 | 0.739 | 0.562 | 0.177 | 0.076 | 15,480 |
| *true labels, drop group* | 0.764 | 0.573 | 0.811 | 0.658 | 0.154 | 0.090 | 15,515 |
| group B threshold relaxed | 0.701 | 0.695 | 0.750 | 0.776 | -0.025 | 0.093 | 15,165 |
| fairlearn reduction, demographic parity | 0.707 | 0.673 | 0.755 | 0.746 | 0.008 | 0.096 | 14,930 |
| fairlearn ThresholdOptimizer | 0.570 | 0.551 | 0.622 | 0.640 | -0.018 | 0.069 | 14,830 |

The equal-opportunity gap is the difference in the share of *good payers* who get approved. It's the
fairness measure that matters most here: a creditworthy applicant in group B should have the same chance as
one in group A.

**1. A model that sees the group learns the label bias.** Trained on the recorded history, the group-B
coefficient is 0.56 (odds of default × 1.75 for the same income, debt and history). Trained on the true
outcomes it is -0.07, about nothing. A creditworthy B applicant gets approved 37% of the time against 81% for A.

**2. Dropping the group helps, but the proxy brings much of it back.** Without the group column the
remaining features still predict group membership with AUC 0.81 (0.66 without region), and the gap is
still 0.23. Dropping region too gets it to 0.18. "We don't use the protected attribute" is not a
fairness argument.

**3. Some of the gap is real.** Even trained on the *true* labels, the gap is 0.15, because group B's good
payers have lower incomes on average and so look riskier. Closing that part is a policy decision, not a
bug fix. The data can't make it for you.

**4. Mitigation is cheap here.** Relaxing group B's threshold until its good payers are approved at the
same rate as A's costs under 1% of profit against "drop group" (15,165 vs 15,259) and approves 58% more of
group B. The fairlearn demographic-parity reduction gets a similar result. `ThresholdOptimizer`
with its default balanced-accuracy objective approves far fewer people overall, because it is optimising a
different goal than the bank's 20% rule. Check what a mitigation optimises before comparing it.

**5. Fixing the labels beats every mitigation.** The model trained on true outcomes has the highest profit
(15,515) *and* a smaller gap than any of the unmitigated models. It isn't available in practice, but it shows
where the problem is.

### What the bank's own audit would see

The "drop group" model, audited against the recorded labels and against the truth:

| audited against | good payers approved A | good payers approved B | defaults among approved A | defaults among approved B |
|---|---|---|---|---|
| recorded history | 0.75 | 0.52 | 0.080 | **0.188** |
| truth | 0.75 | 0.52 | 0.080 | **0.070** |

The approval rates of good payers look the same either way, because the misreports hit good payers at
random. But by its own records the bank thinks its approved B loans default 18.8% of the time, more than
twice group A's rate. In truth they default 7.0%, *less* than group A's. An audit on recorded labels would
argue for tightening on group B when the opposite is true.

## Layout

```
src/lendaudit/data.py          applicants, true and recorded defaults
src/lendaudit/audit.py         features, models, mitigations, group report (fairlearn MetricFrame)
src/lendaudit/experiments.py   group coefficient, proxy strength, audit on recorded labels
tests/                         pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m lendaudit
pytest -q
```

## Limits

Synthetic data, one split and one seed. With honest labels the group coefficient is noise around zero,
but it is noisy because region overlaps with the group; on one of six seeds with 12,000 applicants it reached 0.24. Real lending
decisions are governed by law (in the US, ECOA and fair-lending rules), which this does not try to
address.
