import clean as e
from pathlib import Path
import numpy as np, pandas as pd, mujoco as mj, imageio_ffmpeg as ff
from PIL import Image, ImageFont, ImageDraw

e.root = Path("../rl/resources/robots/g1_description")
df = pd.read_csv("episodes.csv").set_index("uid")
folder = Path("films")
folder.mkdir(exist_ok=True)


def font(n):
    return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", n)


big = font(29)
reg = font(22)
sm = font(19)


def shot(name, uid, title):
    scene, h = uid.split("_")[:2]
    h = float(h) if "." in h else int(h)
    row = df.loc[uid]
    m = e.model(scene, h)
    m.vis.global_.offwidth = 1280
    m.vis.global_.offheight = 720
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = 0.35
    m.vis.headlight.diffuse[:] = 0.72
    m.vis.rgba.haze[:] = [0.72, 0.82, 0.86, 1]
    m.vis.map.fogstart = 2
    m.vis.map.fogend = 8
    for k in range(m.ngeom):
        if (m.geom(k).name or "").startswith("step"):
            m.geom_rgba[k] = [0.85, 0.49, 0.19, 1] if k % 2 else [0.69, 0.36, 0.12, 1]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.azimuth = 114
    cam.elevation = -17
    cam.distance = 2.65
    t = np.load("paths/" + uid + ".npy")
    frames = []
    out = ff.write_frames(
        str(folder / (name + ".mp4")),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        output_params=["-threads", "3", "-movflags", "+faststart"],
    )
    out.send(None)
    with mj.Renderer(m, 396, 880) as r:
        for j in list(range(0, len(t) - 1, 2)) + [len(t) - 1]:
            q = t[j]
            d.qpos[:] = q
            mj.mj_forward(m, d)
            cam.lookat[:] = [q[0] + 0.27, q[1] * 0.65, 0.66 + max(0, q[2] - 0.8) * 0.8]
            r.update_scene(d, camera=cam)
            im = Image.new("RGB", (1280, 720), "#0D302D")
            dr = ImageDraw.Draw(im)
            im.paste(Image.fromarray(r.render()).resize((1280, 576)), (0, 74))
            dr.text((30, 16), title, font=big, fill="white")
            dr.text((938, 21), "第六组     MuJoCo 动力学回放", font=reg, fill="#9FEDD8")
            label = f"时间 {(j+1)*.02:.2f} s      骨盆 x = {q[0]:.2f} m      高度 z = {q[2]:.2f} m      目标 {row.cmd:g} m/s      提前 {row.switch_m:g} m 调速"
            dr.text((28, 670), label, font=reg, fill="white")
            if j == len(t) - 1:
                dr.text(
                    (1120, 665),
                    {"pass": "通过", "fall": "跌倒", "timeout": "超时"}[row.result],
                    fill="#F9BF81",
                    font=big,
                )
            out.send(im.tobytes())
            if j % 4 == 0 or j == len(t) - 1:
                frames.append(im.resize((768, 432)).quantize(128, dither=0))
            if j == max(0, int(len(t) * 0.62) // 2 * 2):
                im.save(folder / (name + ".jpg"), quality=92)
        for _ in range(25):
            out.send(im.tobytes())
    out.close()
    frames[0].save(
        folder / (name + ".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=[80] * (len(frames) - 1) + [1000],
        loop=0,
    )


if __name__ == "__main__":
    for _, r in pd.read_csv("clips.csv").iterrows():
        print(r.uid, flush=True)
        shot(r.filename, r.uid, r.title)
