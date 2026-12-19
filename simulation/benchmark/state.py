from analyse import *

# action comparison strictly uses pre-switch state, from the 0.5 control at the same start
F = []
for i in range(24):
    base = np.load(f"paths/step_6.0_{i}_0.5_0.5.npy")
    j = np.flatnonzero(base[:, 0] >= 1.5)[0]
    # Verify matched histories for each condition at this index
    for uid in s[(s.idx == i) & (s.switch_m == 0.5)].uid:
        assert np.allclose(
            base[: j + 1], np.load("paths/" + uid + ".npy")[: j + 1], atol=1e-6
        ), uid
    u = base[j]
    F.append(
        [
            i,
            (j + 1) * 0.02,
            ((j + 1) % 40) / 40,
            base[0, 0],
            u[0],
            u[1],
            u[2],
            (u[0] - base[j - 1, 0]) / 0.02,
        ]
    )
f = pd.DataFrame(F, columns=["idx", "t", "phase", "x_first", "x", "y", "z", "vx"])
save(f, "switch_state")
train = s[(s.idx < 12) & (s.switch_m == 0.5)]
Y = train.pivot(index=["h", "idx"], columns="cmd", values="ok")
rows = []
for h in sorted(s.h.unique()):
    X = Y.loc[h]
    for i in range(12, 24):
        dis = np.abs(f.phase[:12] - f.phase[i])
        dis = np.minimum(dis, 1 - dis)
        for name, w in [
            ("height", np.ones(12)),
            ("phase_kernel", np.exp(-dis / 0.12)),
            ("start_kernel", np.exp(-abs(f.x_first[:12] - f.x_first[i]) / 0.06)),
        ]:
            v = (X.mul(np.asarray(w), axis=0).sum() / w.sum()).idxmax()
            a = s[(s.idx == i) & (s.h == h) & (s.cmd == v) & (s.switch_m == 0.5)].copy()
            a["method"] = name
            rows.append(a)
z = pd.concat(rows)
save(summary(z, ["method"]), "state_effect")
save(z[["method", "uid", "h", "idx", "cmd", "result"]], "state_pairs")
print(summary(z, ["method"]))
