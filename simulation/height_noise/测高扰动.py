import numpy as np, csv

rng = np.random.default_rng(20261216)


def select(h):
    return np.argmax(
        0.7 * np.exp(-np.abs(h[:, None] - [4, 6, 8, 10]) / 2)
        + 0.3 * np.array([0.080, 0.076, 0.085, 0.085]),
        axis=1,
    )


with open("测高扰动结果.csv", "w", encoding="utf-8-sig", newline="") as out:
    w = csv.writer(out)
    w.writerow(
        [
            "高度cm",
            "单次标准差cm",
            "固定偏差cm",
            "帧间相关系数",
            "单次换卡率%",
            "三次均值换卡率%",
        ]
    )
    for h in [6, 6.5, 6.9]:
        for sd in [0.2, 0.4, 0.6]:
            for bias, rho in [(0, 0), (0, 0.8), (0.6, 0)]:
                x = (
                    h
                    + bias
                    + sd
                    * (
                        np.sqrt(rho) * rng.normal(size=(10000, 1))
                        + np.sqrt(1 - rho) * rng.normal(size=(10000, 3))
                    )
                )
                row = [h, sd, bias, rho] + [
                    round(np.mean(select(y) != select(np.array([h]))[0]) * 100, 2)
                    for y in [x[:, 0], x.mean(1)]
                ]
                w.writerow(row)
                if h == 6.5:
                    print(row)
