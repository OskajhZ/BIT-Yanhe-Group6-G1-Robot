import os, sys
from pathlib import Path
import numpy as np, mujoco as mj
from PIL import Image, ImageDraw, ImageFont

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
    m.vis.global_.offwidth = 800
    m.vis.global_.offheight = 600
    return m


m = model(6)
d = mj.MjData(m)
cam = mj.MjvCamera()
cam.azimuth = 108
cam.elevation = -12
cam.distance = 2.45
font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 21)


def film(name, paths, labs):
    ts = [np.load(p) for p in paths]
    frames = []
    with mj.Renderer(m, 400, 512) as r:
        for j in list(range(0, max(map(len, ts)), 4)) + [max(map(len, ts)) - 1]:
            im = Image.new("RGB", (1024, 476), "#112f31")
            dr = ImageDraw.Draw(im)
            for i, t in enumerate(ts):
                q = t[min(j, len(t) - 1)]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                cam.lookat[:] = [q[0] + 0.17, 0, 0.65]
                r.update_scene(d, camera=cam)
                im.paste(Image.fromarray(r.render()), (512 * i, 40))
                dr.text((512 * i + 16, 6), labs[i], font=font, fill="#f3faf7")
                dr.text(
                    (512 * i + 16, 441),
                    f"骨盆 x = {q[0]:.2f} m      高度 z = {q[2]:.2f} m"
                    + ("    已结束" if j >= len(t) - 1 else ""),
                    font=font,
                    fill="#9deec9",
                )
            if j == 160:
                im.save(name + ".jpg")
            frames.append(im.quantize(160, dither=0))
        frames[0].save(
            name + ".gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=[80] * (len(frames) - 1) + [1600],
        )


film(
    "trial",
    ["tracks/6_11_0.7.npy", "tracks/6_11_0.9.npy"],
    [
        "MuJoCo    6 cm     0.7 m/s     起点 +3 cm",
        "MuJoCo    6 cm     0.9 m/s     起点 +3 cm",
    ],
)
film(
    "counter",
    ["tracks/6_7_0.7.npy", "tracks/6_7_0.9.npy"],
    [
        "MuJoCo    6 cm     0.7 m/s     起点 -5 cm",
        "MuJoCo    6 cm     0.9 m/s     起点 -5 cm",
    ],
)
