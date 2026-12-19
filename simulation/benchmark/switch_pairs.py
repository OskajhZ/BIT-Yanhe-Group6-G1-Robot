"""Compare switches for exactly the same start and height."""

import pandas as pd

a = pd.read_csv("episodes.csv").query("scene=='step' and cmd==1")
pairs = a.pivot(
    index=["height_or_deg", "idx"], columns="switch_m", values=["uid", "result", "foot"]
)
assert len(pairs) == 264 and not pairs.isna().any().any()
pairs.columns = [f"{field}_{dist}m" for field, dist in pairs.columns]
pairs["changed_result"] = pairs["result_0.5m"] != pairs["result_1.0m"]
pairs["changed_foot"] = pairs["foot_0.5m"] != pairs["foot_1.0m"]
print(pd.crosstab(pairs["result_0.5m"], pairs["result_1.0m"]))
print(pd.crosstab(pairs.changed_result, pairs.changed_foot))
pairs.to_csv("data/switch_pairs.csv")
