"""python -m lendaudit"""
import warnings

import pandas as pd

from lendaudit.audit import audit
from lendaudit.data import applicants
from lendaudit.experiments import audit_with_recorded_labels, group_coefficient, proxy_strength

warnings.simplefilter("ignore")
pd.set_option("display.width", 250)


def main() -> None:
    df = applicants()
    t = df.groupby("group")[["defaulted", "recorded_default", "income_k"]].mean().round(3)
    print("== applicants by group (defaulted = truth, recorded_default = what the history says)")
    print(t.to_string())
    print("\n== approval policies on the test set, judged against the true outcomes")
    print(audit(df).to_string(index=False))
    print("\n== weight the model puts on the group when it may see it")
    print(group_coefficient(df).to_string(index=False))
    print("\n== can the model still tell the groups apart without the group column?")
    print(proxy_strength(df).to_string(index=False))
    print("\n== the 'drop group' model audited against recorded labels and against the truth")
    print(audit_with_recorded_labels(df).to_string(index=False))


if __name__ == "__main__":
    main()
