from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#93A7A3",
        "text.color": "#163932",
        "axes.labelcolor": "#21463c",
        "xtick.color": "#35554D",
        "ytick.color": "#35554D",
        "axes.unicode_minus": False,
    }
)


def read(s):
    return pd.read_csv("data/" + s + ".csv")


Path("fig").mkdir(exist_ok=True)


def start(title):
    global f, a
    f, a = plt.subplots(figsize=(11, 6))
    f.subplots_adjust(left=0.1, bottom=0.19, right=0.96, top=0.84)
    f.text(0.055, 0.91, title, fontsize=21, fontweight="bold")


def save(name, label):
    f.text(0.055, 0.035, label, fontsize=11, color="#48645D")
    f.savefig("fig/" + name + ".png", dpi=175)
    plt.close()


def hm(p):
    from matplotlib.colors import LinearSegmentedColormap

    a.imshow(
        p,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list(
            "g", ["#F7E3D0", "#FFFAED", "#84CBAD", "#005939"]
        ),
        vmin=0,
        vmax=1,
    )
    a.set_xticks(range(len(p.columns)), p.columns)
    a.set_yticks(range(len(p)), p.index)
    for (i, j), v in np.ndenumerate(p.to_numpy()):
        a.text(
            j,
            i,
            f"{100*v:.0f}",
            color="white" if v > 0.79 else "#153B30",
            ha="center",
            va="center",
            fontsize=11,
        )


for dist in [0.5, 1]:
    start(f"距台阶 {dist:g} 米切换指令时的通过率（%）")
    hm(
        read("grid")
        .query("scene=='step' and switch_m==@dist")
        .pivot(index="h", columns="cmd", values="p")
    )
    a.set(ylabel="台阶高度（厘米）", xlabel="目标速度（米/秒）")
    save(
        "速度矩阵" + str(dist),
        "每格 24 个配对起点，数值四舍五入。指令 0.5 与巡航相同，在两个距离下作为一致性校验。",
    )
start("换到新起点后，各种选速规则的通过率")
m = read("policies").pivot(index="method", columns="split", values="p")
labs = dict(
    default="默认速度",
    fixed09="固定 0.9",
    global_="全局择优",
    nearest="最近高度",
    smooth="邻近加权",
    quality="综合评分",
    gate="证据门控",
)
m = m.loc[[k.rstrip("_") for k in labs]]
for i, (k, label, col) in enumerate(
    [("seen", "同高度新起点", "#006747"), ("unseen", "留出整个高度", "#CA6429")]
):
    a.bar_label(
        a.bar(
            np.arange(len(m)) + (i - 0.5) * 0.37,
            m[k] * 100,
            0.37,
            label=label,
            color=col,
        ),
        fmt="%.1f",
        padding=3,
        fontsize=11,
    )
a.set_xticks(range(len(m)), labs.values())
a.legend(ncol=2, frameon=False)
a.set_ylim(0, 100)
a.set_ylabel("通过率（%）")
save(
    "策略消融",
    "每组 11 个高度 × 12 个留出起点，使用相同轨迹库离线比较。全局择优按可用历史数据选固定动作。",
)
start("遇到新高度后，前 24 次尝试能通过几次？")
z = read("learning_pool")
for k, l, c in zip(
    ["random", "fixed09", "greedy", "ucb", "warm_ucb", "prior"],
    ["随机", "固定 0.9", "贪心", "UCB", "有历史的 UCB", "只用邻近经验"],
    ["#869BA8", "#225C9C", "#6A4097", "#D6891D", "#00815C", "#B13E2B"],
):
    t = z[z.method == k]
    a.plot(t.trial, t.mean_wins, label=l, lw=2.5, color=c)
a.set(xlabel="尝试次数", ylabel="累计成功次数（均值）")
a.legend(ncol=2, frameon=False, fontsize=11)
a.grid(axis="y", alpha=0.15)
save(
    "在线学习",
    "固定提前 0.5 米调速。每个高度对同一批 24 个起点重排 200 次，为轨迹回放，不增加动力学回合。",
)
start("其他场景中的通过率（%）")
p = (
    read("transfer_pool")
    .pivot(index="scene", columns="method", values="p")
    .loc[
        ["long", "short", "lowmu", "yaw", "stairs", "slope"],
        ["default", "fixed09", "source_global", "target_fit"],
    ]
)
p.columns = ["默认 0.5", "固定 0.9", "从单级台阶迁移", "目标场景内选速"]
p.index = ["长平台", "短平台", "低摩擦", "斜向接近", "三级楼梯", "上坡"]
hm(p)
save(
    "场景迁移",
    "各条件使用 12 个留出起点。不同类别的几何和终点不同，比较同一行的策略表现。",
)
start("提前半米和一米调速的通过率对照")
for d, c in [(0.5, "#006747"), (1, "#CB6726")]:
    z = read("action").query("switch_m==@d")
    a.plot(z.cmd, 100 * z.p, "o-", color=c, lw=2.8, label=f"提前 {d:g} m 切换的通过率")
a.set(xlabel="目标速度（米/秒）", ylabel="通过率（%）", ylim=(0, 100))
a.legend(frameon=False, loc="upper left", fontsize=11)
a.grid(axis="y", alpha=0.15)
save(
    "速度与通过率",
    "11 种高度等权汇总，每个点 264 回合。各档峰值倾角、通过用时和关节绝对功见 action.csv。",
)
