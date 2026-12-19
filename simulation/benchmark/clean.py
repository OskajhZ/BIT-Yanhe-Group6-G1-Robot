import mujoco as mj, numpy as np, torch, math, csv, os
from pathlib import Path
from multiprocessing import Pool

torch.set_num_threads(1)
root = Path("../rl/resources/robots/g1_description")


def model(scene, h):
    def box(i, x, l, z):
        return f'<geom name="step{i}" type="box" size="{l/2} 1 {z/2}" pos="{x+l/2} 0 {z/2}" rgba=".85 .48 .13 1"/>'

    if scene == "stairs":
        geo = "".join(
            box(i, 2 + i * 0.32, 0.32, (i + 1) * h / 100) for i in range(3)
        ) + box(3, 2.96, 2, 3 * h / 100)
    elif scene == "slope":
        a = np.radians(h)
        l = 1 / np.cos(a)
        z = np.tan(a)
        geo = (
            f'<geom name="step0" type="box" size="{l/2} 1 .02" pos="{2.5+.02*np.sin(a)} 0 {z/2-.02*np.cos(a)}" quat="{np.cos(a/2)} 0 {-np.sin(a/2)} 0" rgba=".85 .48 .13 1"/>'
            + box(1, 3, 2, z)
        )
    else:
        geo = box(0, 2, {"long": 3, "short": 0.35}.get(scene, 0.7), h / 100)
    f = root / f"new{scene}{h}.xml"
    f.write_text(
        (root / "scene.xml").read_text().replace("</worldbody>", geo + "</worldbody>")
    )
    m = mj.MjModel.from_xml_path(str(f))
    m.opt.timestep = 0.002
    if scene == "lowmu":
        m.geom_friction[:, 0] = 0.45
    return m


def batch(args):
    scene, h = args
    m = model(scene, h)
    pol = torch.jit.load(
        "../rl/deploy/pre_train/g1/motion.pt", map_location="cpu"
    ).eval()
    q0 = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2)
    kp = np.array([100, 100, 100, 150, 40, 40] * 2)
    kd = np.array([2, 2, 2, 4, 2, 2] * 2)
    feet = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    step = m.geom("step0").id
    goal = 3.3 if scene in ("stairs", "slope") else 3
    rows = []
    for i, start in enumerate(np.random.default_rng(1661).uniform(-0.24, 0.24, 24)):
        for dist in [0.5, 1.0] if scene == "step" else [0.5]:
            for v in (
                [0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
                if scene == "step"
                else [0.5, 0.7, 0.8, 0.9, 1.0]
            ):
                pol.reset_memory()
                d = mj.MjData(m)
                d.qpos[0] = start
                if scene == "yaw":
                    d.qpos[3:7] = [math.cos(math.pi / 36), 0, 0, math.sin(math.pi / 36)]
                target = q0
                act = np.zeros(12)
                hist = []
                ma = work = 0
                out = "timeout"
                cross = -1
                first = "none"
                phase0 = hitx = speed = hit_t = None
                sl = [0, 0]
                slip = []
                for j in range(1, 5001):
                    d.ctrl[:] = kp * (target - d.qpos[7:]) - kd * d.qvel[6:]
                    mj.mj_step(m, d)
                    if j % 10:
                        continue
                    hist.append(d.qpos.copy())
                    w, x, y, z = d.qpos[3:7]
                    g = [
                        2 * (w * y - z * x),
                        -2 * (z * y + w * x),
                        1 - 2 * (w * w + z * z),
                    ]
                    t = j * 0.002
                    ph = t % 0.8 / 0.8
                    tilt = math.degrees(math.acos(np.clip(-g[2], -1, 1)))
                    ma = max(ma, tilt)
                    work += np.abs(d.qfrc_actuator[6:] * d.qvel[6:]).sum() * 0.02
                    contacts = set()
                    for c in d.contact:
                        a, b = c.geom1, c.geom2
                        if m.geom_bodyid[b] == 0:
                            a, b = b, a
                        if m.geom_bodyid[a] != 0 or m.geom_bodyid[b] not in feet:
                            continue
                        k = feet.index(m.geom_bodyid[b])
                        contacts.add(k)
                        if first == "none" and a == step:
                            first = "LR"[k]
                            phase0 = ph
                            hitx = d.qpos[0]
                            speed = d.qvel[0]
                            hit_t = t
                    for k, body in enumerate(feet):
                        footvel = np.empty(6)
                        if k in contacts:
                            mj.mj_objectVelocity(
                                m, d, mj.mjtObj.mjOBJ_BODY, body, footvel, 0
                            )
                        sl[k] = (
                            sl[k] + 1
                            if k in contacts and np.linalg.norm(footvel[3:5]) > 0.3
                            else 0
                        )
                        if sl[k] == 3:
                            slip.append(t)
                    if tilt > 45 or d.qpos[2] < 0.45:
                        out = "fall"
                        break
                    if d.qpos[0] >= goal and cross < 0:
                        cross = j
                    if cross > 0 and j - cross >= 250:
                        out = "pass"
                        break
                    phase = 2 * math.pi * ph
                    obs = np.r_[
                        d.qvel[3:6] * 0.25,
                        g,
                        2 * (v if d.qpos[0] >= 2 - dist else 0.5),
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
                uid = f"{scene}_{h}_{i}_{dist}_{v}"
                np.save(f"paths/{uid}.npy", np.array(hist, dtype="f"))
                rows.append(
                    [
                        uid,
                        scene,
                        h,
                        i,
                        start,
                        dist,
                        v,
                        out,
                        t,
                        ma,
                        d.qpos[0],
                        d.qpos[1],
                        work,
                        first,
                        hit_t,
                        phase0,
                        hitx,
                        speed,
                        sum(s <= t - (0.2 if out == "fall" else 0) for s in slip),
                    ]
                )
    print(scene, h, len(rows), sum(r[7] == "pass" for r in rows), flush=True)
    return rows


if __name__ == "__main__":
    os.makedirs("paths", exist_ok=True)
    tasks = (
        [("step", h / 2) for h in range(8, 19)]
        + [(s, h) for s in ["long", "short", "lowmu", "yaw"] for h in [5, 6, 7]]
        + [("stairs", h) for h in [3, 4, 5, 6]]
        + [("slope", h) for h in [5, 10, 15]]
    )
    with Pool(int(os.environ.get("G1_WORKERS", "4"))) as p, open(
        "episodes.csv", "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            "uid scene height_or_deg idx start_m switch_m cmd result time_s tilt_deg end_x end_y joint_abs_J foot contact_s phase hit_x vx_hit slide_proxy".split()
        )
        for rows in p.imap_unordered(batch, tasks):
            writer.writerows(rows)
            f.flush()
