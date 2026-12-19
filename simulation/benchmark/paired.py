import pandas as pd, numpy as np

a = pd.read_csv("episodes.csv")
a["ok"] = (a.result == "pass").astype(int)
t = a.query("scene=='step' and idx>=12")
b = (
    t.groupby(["switch_m", "cmd"])
    .agg(n=("ok", "size"), passed=("ok", "sum"), peak=("tilt_deg", "mean"))
    .reset_index()
)
b.to_csv("data/fixed.csv", index=False)
X = t.query("cmd==1 and switch_m==0.5").pivot(
    index="idx", columns="height_or_deg", values="ok"
)
r = np.random.default_rng(1220).integers(12, size=(10000, 12))
R = []
for (split, method), g in pd.read_csv("data/policy_pairs.csv").groupby(
    ["split", "method"]
):
    y = g.pivot(index="idx", columns="h", values="ok")
    d = (y - X).to_numpy()
    assert d.shape == (12, 11) and np.isfinite(d).all()
    R.append(
        [
            split,
            method,
            int(y.values.sum()),
            (d == 1).sum(),
            (d == -1).sum(),
            d.mean() * 100,
            *np.percentile(d[r].mean((1, 2)) * 100, [2.5, 97.5]),
        ]
    )
pd.DataFrame(
    R, columns="split method success wins losses diff_pp low_pp high_pp".split()
).to_csv("data/paired.csv", index=False, float_format="%.3f")
print(R[3])
