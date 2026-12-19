import mujoco as mj, numpy as np, torch, math, csv, os
from pathlib import Path
from multiprocessing import Pool

torch.set_num_threads(1)
root = Path("../rl/resources/robots/g1_description")


def model(h):
    xml = (
        (root / "scene.xml")
        .read_text()
        .replace(
            "</worldbody>",
            f'<geom name="step" type="box" size="0.35 1 {h/200}" pos="2.35 0 {h/200}" rgba=".85 .48 .13 1"/></worldbody>',
        )
    )
    f = root / f"test{h}.xml"
    if not f.exists():
        f.write_text(xml)
    m = mj.MjModel.from_xml_path(str(f))
    m.opt.timestep = 0.002
    return m


def batch(h):
    m = model(h)
    pol = torch.jit.load(
        "../rl/deploy/pre_train/g1/motion.pt", map_location="cpu"
    ).eval()
    q0 = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2)
    kp = np.array([100, 100, 100, 150, 40, 40] * 2)
    kd = np.array([2, 2, 2, 4, 2, 2] * 2)
    rows = []
    for i in range(20):
        for v in [0.3, 0.5, 0.7, 0.9]:
            pol.reset_memory()
            d = mj.MjData(m)
            d.qpos[0] = (i - 9.5) * 0.02
            target = q0
            act = np.zeros(12)
            hist = []
            ma = 0
            out = "timeout"
            cross = -1
            for j in range(1, 5001):
                d.ctrl[:] = kp * (target - d.qpos[7:]) - kd * d.qvel[6:]
                mj.mj_step(m, d)
                if j % 10:
                    continue
                hist.append(d.qpos.copy())
                w, x, y, z = d.qpos[3:7]
                g = [2 * (w * y - z * x), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
                tilt = math.degrees(math.acos(np.clip(-g[2], -1, 1)))
                ma = max(ma, tilt)
                if tilt > 45 or d.qpos[2] < 0.45:
                    out = "fall"
                    break
                if d.qpos[0] >= 3 and cross < 0:
                    cross = j
                if cross > 0 and j - cross >= 250:
                    out = "pass"
                    break
                t = j * 0.002
                phase = 2 * math.pi * (t % 0.8) / 0.8
                obs = np.r_[
                    d.qvel[3:6] * 0.25,
                    g,
                    2 * (v if d.qpos[0] >= 1 else 0.5),
                    0,
                    0,
                    d.qpos[7:] - q0,
                    d.qvel[6:] * 0.05,
                    act,
                    np.sin(phase),
                    np.cos(phase),
                ]
                with torch.no_grad():
                    act = pol(torch.from_numpy(obs.astype("f")[None])).numpy()[0]
                target = q0 + act * 0.25
            np.save(f"tracks/{h}_{i}_{v}.npy", np.array(hist))
            rows.append(
                [
                    h,
                    i,
                    round((i - 9.5) * 0.02, 2),
                    v,
                    out,
                    j * 0.002,
                    round(ma, 2),
                    round(d.qpos[0], 3),
                ]
            )
    print(
        h,
        [sum(a[4] == "pass" and a[3] == v for a in rows) for v in [0.3, 0.5, 0.7, 0.9]],
        flush=True,
    )
    return rows


if __name__ == "__main__":
    os.makedirs("tracks", exist_ok=True)
    with Pool(int(os.environ.get("G1_WORKERS", "4"))) as p, open(
        "runs.csv", "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            ["cm", "idx", "x0", "cmd", "result", "seconds", "peak_deg", "end_x"]
        )
        for rows in p.map(batch, [4, 5, 5.5, 6, 6.5, 7]):
            writer.writerows(rows)
