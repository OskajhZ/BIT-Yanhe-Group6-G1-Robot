import numpy as np, pandas as pd
from pathlib import Path

out = Path("data")
out.mkdir(exist_ok=True)


def save(x, n):
    x.to_csv(out / (n + ".csv"), encoding="utf-8-sig", index=False, float_format="%.6f")


df = pd.read_csv("episodes.csv").sort_values("uid")
assert len(df) == 8088 and df.uid.is_unique
df["ok"] = df.result.eq("pass").astype(int)
df["fall"] = df.result.eq("fall").astype(int)
df["success_s"] = df.time_s.where(df.ok == 1)
df["success_J"] = df.joint_abs_J.where(df.ok == 1)
df["score"] = (
    df.ok - 0.4 * df.fall - 0.1 * df.tilt_deg.clip(0, 45) / 45 - 0.1 * df.time_s / 10
)
df["h"] = df.height_or_deg


def summary(x, k):
    a = (
        x.groupby(k)
        .agg(
            n=("ok", "size"),
            passes=("ok", "sum"),
            p=("ok", "mean"),
            falls=("fall", "sum"),
            median_pass_s=("success_s", "median"),
            median_pass_J=("success_J", "median"),
            mean_peak_deg=("tilt_deg", "mean"),
            events=("slide_proxy", "sum"),
            sec=("time_s", "sum"),
            score=("score", "mean"),
        )
        .reset_index()
    )
    a["timeouts"] = a.n - a.passes - a.falls
    a["events_per_s"] = a.events / a.sec
    return a


save(summary(df, ["scene", "h", "switch_m", "cmd"]), "grid")
save(summary(df, ["scene", "h"]), "terrain")
s = df[df.scene == "step"].copy()
save(summary(s, ["cmd", "switch_m"]), "action")
save(
    summary(
        s.assign(phase_bin=np.floor(s.phase.fillna(-0.125) * 8).astype(int)),
        ["h", "foot", "phase_bin"],
    ),
    "phase",
)
save(summary(s, ["h", "cmd"]), "heat")
train = s[s.idx < 12]
test = s[s.idx >= 12]
acts = sorted(set(zip(train.switch_m, train.cmd)))


def mat(metric):
    return (
        train.groupby(["h", "switch_m", "cmd"])[metric]
        .mean()
        .unstack([1, 2])
        .sort_index(axis=1)
    )


m = mat("ok")
q = mat("score")


def arg(x):
    return x.idxmax()


res = []
for h in m.index:
    for setting in ["seen", "unseen"]:
        r = m if setting == "seen" else m.drop(h)
        y = q if setting == "seen" else q.drop(h)
        w = np.exp(-abs(r.index.to_numpy() - h) / 0.75)
        w /= w.sum()
        global_best = arg(r.mean())
        near = arg(r.loc[min(r.index, key=lambda j: abs(j - h))])
        smooth = arg(r.mul(w, axis=0).sum())
        methods = {
            "default": (0.5, 0.5),
            "fixed09": (0.5, 0.9),
            "global": global_best,
            "nearest": near,
            "smooth": smooth,
            "quality": arg(y.mul(w, axis=0).sum()),
            "gate": (
                near
                if (
                    r.loc[min(r.index, key=lambda j: abs(j - h)), near]
                    - r.loc[min(r.index, key=lambda j: abs(j - h)), global_best]
                )
                >= 0.2
                else global_best
            ),
        }
        for name, (d, v) in methods.items():
            a = test[(test.h == h) & (test.cmd == v) & (test.switch_m == d)].copy()
            assert len(a) == 12
            a["method"] = name
            a["split"] = setting
            res.append(a)
z = pd.concat(res)
save(
    z[
        [
            "split",
            "method",
            "uid",
            "h",
            "idx",
            "cmd",
            "switch_m",
            "ok",
            "result",
            "score",
        ]
    ],
    "policy_pairs",
)
save(summary(z, ["split", "method"]), "policies")
save(summary(z, ["split", "method", "h", "cmd", "switch_m"]), "by_height")
# Transfer only identical commands and switching distance. Target oracle uses target exploration subset.
r = df[(df.switch_m == 0.5) & df.cmd.isin([0.5, 0.7, 0.8, 0.9, 1])]
src = r[(r.scene == "step") & (r.idx < 12)].groupby(["h", "cmd"]).ok.mean().unstack()
tr = []
for (scene, h), g in r[r.scene != "step"].groupby(["scene", "h"]):
    for name, v in {
        "default": 0.5,
        "fixed09": 0.9,
        "source_global": src.mean().idxmax(),
        "target_fit": g[g.idx < 12].groupby("cmd").ok.mean().idxmax(),
        **(
            {"same_height": src.loc[h].idxmax()}
            if h in src.index and scene not in ["slope", "stairs"]
            else {}
        ),
    }.items():
        x = g[(g.idx >= 12) & (g.cmd == v)].copy()
        x["method"] = name
        tr.append(x)
z = pd.concat(tr)
save(summary(z, ["scene", "h", "method", "cmd"]), "transfer")
save(summary(z, ["scene", "method"]), "transfer_pool")
# Cold start, held-out height. Each run samples the 24 contexts once in shuffled order. No hidden outcomes for chosen method.
rng = np.random.default_rng(260616)
raw = []
for h, g in r[r.scene == "step"].groupby("h"):
    Y = g.pivot(index="idx", columns="cmd", values="ok").values
    prior = src.drop(h)
    w = np.exp(-abs(prior.index.values - h) / 0.75)
    prior = w @ prior.values / w.sum()
    R = 200
    I = np.arange(R)
    order = np.array([rng.permutation(24) for _ in I])
    noise = rng.random((24, R, 5)) * 1e-8
    for meth in ["random", "fixed09", "greedy", "ucb", "warm_ucb", "prior"]:
        n = np.zeros((R, 5))
        wins = n.copy()
        tot = np.zeros(R)
        first = np.full(R, 25)
        if meth == "warm_ucb":
            n += 3
            wins += 3 * prior
        for t in range(24):
            if meth == "random":
                j = rng.integers(5, size=R)
            elif meth == "prior":
                j = np.full(R, prior.argmax())
            elif meth == "fixed09":
                j = np.full(R, 3)
            else:
                u = wins / np.maximum(n, 1) + (
                    np.sqrt(2 * np.log(t + 2) / np.maximum(n, 1))
                    if "ucb" in meth
                    else 0
                )
                j = np.argmax(np.where(n == 0, 99, u) + noise[t], axis=1)
            val = Y[order[:, t], j]
            wins[I, j] += val
            n[I, j] += 1
            tot += val
            first[(first == 25) & (val == 1)] = t + 1
            raw.append(
                [
                    h,
                    meth,
                    t + 1,
                    tot.mean(),
                    (first <= t + 1).mean(),
                    np.percentile(tot, 10),
                    np.percentile(tot, 90),
                ]
            )
a = pd.DataFrame(
    raw, columns=["h", "method", "trial", "mean_wins", "ever_passed", "p10", "p90"]
)
save(a, "learning")
save(
    a.groupby(["method", "trial"])[["mean_wins", "ever_passed"]].mean().reset_index(),
    "learning_pool",
)
print(df.result.value_counts())
