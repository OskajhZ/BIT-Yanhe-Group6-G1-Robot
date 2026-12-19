import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
import clean
import numpy as np, mujoco as m, torch, math

root = Path("../rl/resources/robots/g1_description")


def ref(x):
    return np.where(x < 4.655, 0.48 * np.sin(1.35 * x), 0.0)


def make(st):
    xml = (
        (root / "newstairs6.xml")
        .read_text()
        .replace("0.2 0.3 0.4", "0.63 0.64 0.62")
        .replace("0.1 0.2 0.3", "0.60 0.61 0.60")
        .replace("0.8 0.8 0.8", "0.47 0.48 0.46")
        .replace('0 0 0" rgb2="0 0 0', '0.8 0.85 0.9" rgb2="0.75 0.77 0.8')
        .replace("0.1 0.1 0.1", "0.42 0.42 0.42")
    )
    import re

    def move(t):
        return t[1] + str(float(t[2]) + 5.25)

    xml = re.sub(r'(<geom name="step.*?pos=")([0-9.]+)', move, xml)
    items = [
        '<geom name="platformext" type="box" pos="12.21 0 .09" size="2 1 .09" rgba=".85 .48 .13 1"/>'
    ]

    def box(x, y, z, a, b, c, col, ang=0):
        items.append(
            f'<geom type="box" pos="{x} {y} {z}" size="{a} {b} {c}" rgba="{col} 1" euler="0 0 {ang}" contype="0" conaffinity="0"/>'
        )

    for k in [-1, 1]:
        box(3, k * 3, 1.7, 8, 0.03, 1.7, ".86 .85 .8")
        box(3, k * 2.96, 0.12, 8, 0.02, 0.12, ".15 .22 .26")
        for j in range(-2, 10, 2):
            box(j, k * 2.94, 1.83, 0.87, 0.03, 0.68, ".24 .36 .43")
            box(j, k * 2.90, 1.83, 0.016, 0.03, 0.68, ".8 .81 .8")
            box(j, k * 1.5, 3.14, 0.73, 0.11, 0.02, "1 1 1")
    box(3, 0, 3.2, 8, 3, 0.03, ".88 .89 .91")
    box(15, 0, 1.6, 0.02, 3, 1.6, ".72 .75 .75")
    for j in range(7):
        x = 0.6 * j
        y = (-1) ** j * (1.65 + 0.22 * np.cos(j))
        for i in range(1 + j % 3):
            box(x, y, 0.21 + 0.42 * i, 0.3, 0.26, 0.208, ".66 .46 .27")
            box(x, y, 0.21 + 0.42 * i, 0.036, 0.262, 0.21, ".84 .68 .47")
    if not st:
        for x in np.arange(0, 7.24, 0.055):
            box(
                x,
                ref(x),
                0.002,
                0.038,
                0.035,
                0.001,
                ".01 .32 .74",
                np.arctan(0.648 * np.cos(1.35 * x)),
            )
        for x, y in [(1.2, -0.52), (3.45, 0.52), (5.7, 0.82)]:
            box(x, y, 0.4, 0.21, 0.23, 0.4, ".89 .31 .07")
            box(x, y, 0.61, 0.214, 0.234, 0.06, ".95 .95 .93")
    f = root / "hall17.xml"
    f.write_text(xml.replace("</worldbody>", "".join(items) + "</worldbody>"))
    model = m.MjModel.from_xml_path(str(f))
    model.opt.timestep = 0.002
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    model.vis.quality.offsamples = 2
    model.vis.map.fogstart = 12
    model.vis.map.fogend = 20
    return model


def run(model, v, dist, start):
    d = m.MjData(model)
    pol = torch.jit.load(
        "../rl/deploy/pre_train/g1/motion.pt", map_location="cpu"
    ).eval()
    pol.reset_memory()
    d.qpos[0] = start
    q0 = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2)
    kp = np.array([100, 100, 100, 150, 40, 40] * 2)
    kd = np.array([2, 2, 2, 4, 2, 2] * 2)
    target = q0
    act = np.zeros(12)
    hist = []
    for j in range(1, 11001):
        d.ctrl[:] = kp * (target - d.qpos[7:]) - kd * d.qvel[6:]
        m.mj_step(model, d)
        if j % 10:
            continue
        hist.append(d.qpos.copy())
        w, x, y, z = d.qpos[3:7]
        g = [2 * (w * y - z * x), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
        X, Y = d.qpos[:2]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        err = np.arctan2(ref(X + 0.55) - Y, 0.55) - yaw
        phase = 2 * math.pi * (j * 0.002 % 0.8 / 0.8)
        obs = np.r_[
            d.qvel[3:6] * 0.25,
            g,
            2 * (0.59 if X < 7.25 - dist else v),
            0,
            0.25 * np.clip(2.3 * err, -0.85, 0.85),
            d.qpos[7:] - q0,
            d.qvel[6:] * 0.05,
            act,
            np.sin(phase),
            np.cos(phase),
        ]
        with torch.no_grad():
            act = pol(torch.from_numpy(obs.astype("f")[None])).numpy()[0]
        target = q0 + act * 0.25
        if X > 11.32 or d.qpos[2] < 0.48 or g[2] > -0.707:
            break
    a = np.array(hist)
    print(a[-1, :3], np.mean(abs(a[:, 1] - ref(a[:, 0]))), flush=True)
    return a


torch.set_num_threads(1)

clean.model("stairs", 6)
model = make(False)

a = run(model, 1.0, 0.5, 0.1)
np.save("rerun.npy", a)
assert a[-1, 0] > 11.3 and a[-1, 2] > 0.84
print(a.shape, flush=True)
if "--render" not in sys.argv:
    sys.exit(0)
import imageio_ffmpeg as ff
from PIL import Image, ImageDraw, ImageFont

out = ff.write_frames(
    "G1_弯道循迹与三级登阶_平台前行.mp4",
    (1280, 720),
    fps=25,
    codec="libx264",
    quality=7,
    macro_block_size=1,
    output_params=["-threads", "3", "-movflags", "+faststart"],
)
out.send(None)
d = m.MjData(model)
cam = m.MjvCamera()
font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 27)
with m.Renderer(model, 720, 1280) as r:
    for j, q in enumerate(a[::2]):
        d.qpos[:] = q
        m.mj_forward(model, d)
        x = q[0]
        t = np.clip((x - 4.3) / 2.4, 0, 1)
        t = t * t * (3 - 2 * t)
        cam.lookat[:] = [x + 0.49, q[1] * 0.65, 0.44 + 0.33 * t]
        cam.azimuth = 26 + 49 * t
        cam.distance = 3.54 - 0.91 * t
        cam.elevation = -32 + 17 * t
        r.update_scene(d, camera=cam)
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        dr.text(
            (22, 18),
            "G1    /    MuJoCo 仿真      "
            + (
                "弯道循迹"
                if x < 5.3
                else "直线接近" if x < 6.75 else "三级登阶" if x < 8.35 else "平台行走"
            ),
            font=font,
            fill="white",
            stroke_width=2,
            stroke_fill="#16302d",
        )
        if j in [35, 110, 200, 260, 300, 320, 340, 360, 380, 400, len(a[::2]) - 1]:
            im.save(f"verified17_{j}.jpg", quality=94)
        out.send(im.tobytes())
out.close()
