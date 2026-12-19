import pandas as pd, numpy as np
from pathlib import Path

a = pd.read_csv("episodes.csv")
z = []
for r in a.itertuples():
    t = np.load("paths/" + r.uid + ".npy")
    assert t.shape == (round(r.time_s * 50), 19) and np.isfinite(t).all()
    assert abs(t[-1, 0] - r.end_x) < 1e-5
    if r.scene == "step" and r.cmd == 0.5 and r.switch_m == 1.0:
        assert np.array_equal(
            t, np.load("paths/" + r.uid.replace("_1.0_0.5", "_0.5_0.5") + ".npy")
        )
    if r.scene == "step":
        b = np.load(f"paths/step_{r.height_or_deg}_{r.idx}_0.5_0.5.npy")
        J = np.flatnonzero(b[:, 0] >= 2 - r.switch_m)
        j = J[0] + 1 if len(J) else len(b)
        assert np.array_equal(t[:j], b[:j]), r.uid
        z.append([r.uid, j * 0.02, (j % 40) / 40])
print("shape, end position and prefix checks passed", len(a), len(z))
pd.DataFrame(z, columns=["uid", "switch_s", "phase_at_switch"]).to_csv(
    "data/prefix_check.csv", index=False
)
