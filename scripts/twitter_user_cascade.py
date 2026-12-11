"""Build the weighted Twitter user–cascade graph and a traceable local example."""

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from itertools import combinations, pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "train_neg", "val": "val", "test": "test"}
EXAMPLE = ["train-134", "train-489", "train-1101"]  # zero-based JSON indices
COLORS = ["#ac5a1c", "#008477", "#ae477d"]
BLUE = "#34659b"
INK = "#162d43"


def read_cascades():
    cascades = {}
    for split, suffix in SPLITS.items():
        path = ROOT / "dataset/twitter" / f"cascade_{suffix}.json"
        for idx, row in enumerate(json.loads(path.read_bytes())):
            seq = row["observed"] + row["label"]
            times = row["observed_timestamp"] + row["label_timestamp"]
            if (
                len(times) != len(seq)
                or any(a > b for a, b in pairwise(times))
                or not seq
                or min(seq) <= 0
            ):
                raise ValueError(f"Invalid cascade {split}-{idx}")
            cascades[f"{split}-{idx}"] = seq
    return cascades


def count_windows(cascades, width):
    marginal, co_windows, co_cascades, df = Counter(), Counter(), Counter(), Counter()
    total = 0
    for seq in cascades.values():
        df.update(set(seq))
        local = Counter()
        for start in range(max(1, len(seq) - width + 1)):
            users = sorted(set(seq[start : start + width]))
            marginal.update(users)
            local.update(combinations(users, 2))
            total += 1
        co_windows.update(local)
        co_cascades.update(local.keys())
    return total, marginal, co_windows, co_cascades, df


def edge_csv(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def overview(out, df, cascades, uu, uc):
    users = {u: i for i, u in enumerate(sorted(df, key=lambda u: (-df[u], u)))}
    events = {
        c: i
        for i, c in enumerate(sorted(cascades, key=lambda c: (-len(cascades[c]), c)))
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.6))
    fig.subplots_adjust(left=0.09, right=0.91, bottom=0.17, top=0.78, wspace=0.34)
    fig.text(0.055, 0.94, "Twitter 全图的连接密度", size=21, color=INK, weight="bold")
    fig.text(
        0.055,
        0.87,
        "按参与级联数和级联长度降序排列，各轴等分为 80 组。颜色表示组内实际连边占可连边的比例。",
        size=10,
        color=INK,
    )
    n = len(users)

    def blocks(ranks):
        group = {k: v * 80 // len(ranks) for k, v in ranks.items()}
        return group, np.bincount(list(group.values()), minlength=80)

    ug, un = blocks(users)
    cg, cn = blocks(events)
    a = np.zeros((80, 80))
    b = np.zeros_like(a)
    for u, v in uu:
        a[ug[u], ug[v]] += 1
        a[ug[v], ug[u]] += 1
    for u, c in uc:
        b[ug[u], cg[c]] += 1
    denom = np.outer(un, un)
    denom[np.diag_indices_from(denom)] -= un
    for ax, grid, title, xlabel, nx in zip(
        axes,
        [a / denom, b / np.outer(un, cn)],
        ["用户 × 用户 · 正 PPMI", "用户 × 级联 · 参与关系"],
        ["用户排名", "级联排名"],
        [n, len(events)],
    ):
        img = ax.imshow(
            np.ma.masked_equal(grid, 0),
            norm=LogNorm(vmin=1e-5, vmax=1),
            cmap="viridis",
            interpolation="nearest",
        )
        ax.set(
            title=title,
            xlabel=xlabel,
            ylabel="用户排名",
            xticks=[0, 39.5, 79],
            yticks=[0, 39.5, 79],
            xticklabels=["1", f"{nx // 2:,}", f"{nx:,}"],
            yticklabels=["1", f"{n // 2:,}", f"{n:,}"],
        )
    cb = fig.colorbar(img, cax=fig.add_axes([0.935, 0.21, 0.012, 0.49]))
    cb.ax.tick_params(labelsize=8)
    fig.text(
        0.055,
        0.046,
        "每条边计一次；左图对称，同一用户自身的连边从分母中剔除。空白格表示该组之间没有连边。",
        size=9,
        color="#496075",
    )
    fig.savefig(out / "overview.png", dpi=180)
    plt.close(fig)


def local_plot(out, cascades, uu, uc, pairs, support, df, width):
    sets = [set(cascades[c]) for c in EXAMPLE]
    only = [
        sorted(s - set.union(*(t for j, t in enumerate(sets) if i != j)))
        for i, s in enumerate(sets)
    ]
    shared = [next(iter(sets[i] & sets[j])) for i, j in ((0, 1), (0, 2), (1, 2))]
    xy = dict(zip(EXAMPLE, [(0, 1.36), (-1.65, -0.88), (1.65, -0.88)]))
    xy.update(zip(shared, [(-0.91, 0.38), (0.91, 0.38), (0, -1.19)]))
    for ids, positions in zip(
        only,
        [
            [(-1.03, 2.0), (1.03, 2.0)],
            [(-2.27, 0.0), (-2.02, -1.91)],
            [(2.27, 0.0), (2.02, -1.91)],
        ],
    ):
        xy.update(zip(ids, positions))
    local_edges = [p for p in combinations(sorted(set.union(*sets)), 2) if p in uu]
    featured = sorted(local_edges, key=lambda p: (-uu[p], p))[:6]
    fig = plt.figure(figsize=(12.2, 6.35), facecolor="#fcfbf8")
    ax = fig.add_axes([0.035, 0.15, 0.625, 0.71])
    side = fig.add_axes([0.685, 0.16, 0.295, 0.66])
    side.axis("off")
    fig.text(
        0.048, 0.925, "Twitter 用户与级联的关联", size=24, color=INK, weight="bold"
    )
    fig.text(
        0.049,
        0.868,
        "三个四人级联，两两共享一位用户。节点使用数据集中的用户 ID 和级联行号。",
        size=11,
        color="#486075",
    )
    ax.set(aspect="equal", xlim=(-2.65, 2.65), ylim=(-2.23, 2.38))
    ax.axis("off")
    for i, c in enumerate(EXAMPLE):
        for u in sets[i]:
            ax.plot(
                [xy[c][0], xy[u][0]],
                [xy[c][1], xy[u][1]],
                color=COLORS[i],
                lw=0.9 + uc[u, c],
                alpha=0.83,
                zorder=1,
            )
    max_ppmi = max(uu[p] for p in featured)
    for u, v in featured:
        curve = FancyArrowPatch(
            xy[u],
            xy[v],
            arrowstyle="-",
            linestyle=(0, (2.2, 2.5)),
            color=BLUE,
            lw=0.9 + 1.3 * uu[u, v] / max_ppmi,
            connectionstyle="arc3,rad=0.14",
            alpha=0.82,
            zorder=2,
        )
        ax.add_patch(curve)
    for u in set.union(*sets):
        x, y = xy[u]
        ax.add_patch(Circle((x, y), 0.239, color="white", ec=BLUE, lw=1.6, zorder=3))
        ax.text(x, y, str(u), size=10.4, ha="center", va="center", color=INK, zorder=4)
    for c, col in zip(EXAMPLE, COLORS):
        x, y = xy[c]
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.53, y - 0.18),
                1.06,
                0.36,
                boxstyle="round,pad=.024,rounding_size=.12",
                facecolor="white",
                edgecolor=col,
                lw=2.1,
                zorder=4,
            )
        )
        ax.text(
            x,
            y,
            c,
            ha="center",
            va="center",
            size=11,
            color=col,
            weight="bold",
            zorder=5,
        )

    def text(x, y, s, **kwargs):
        side.text(
            x, y, s, transform=side.transAxes, color=kwargs.pop("color", INK), **kwargs
        )

    text(0, 0.97, "图中的两类边", fontsize=14, weight="bold")
    text(0, 0.88, "彩色实线   用户参与该级联 · TF-IDF", fontsize=11)
    text(0, 0.808, "蓝色虚线   用户窗口共现 · PPMI", fontsize=11, color=BLUE)
    text(0, 0.645, "共现权重最高的三对用户", fontsize=12, weight="bold")
    text(0, 0.565, "用户对", fontsize=9)
    text(0.59, 0.565, "PPMI", fontsize=9)
    text(0.80, 0.565, "窗口数", fontsize=9)
    for i, p in enumerate(featured[:3]):
        y = 0.48 - i * 0.085
        text(0, y, f"{p[0]}  /  {p[1]}", fontsize=10.5)
        text(0.59, y, f"{uu[p]:.2f}", fontsize=10.5)
        text(0.82, y, str(pairs[p]), fontsize=10.5)
    c = EXAMPLE[0]
    u = shared[0]
    text(0, 0.145, "参与边示例", fontsize=12, weight="bold")
    text(
        0,
        0.065,
        f"{u}  →  {c}     TF-IDF  {uc[u, c]:.3f}",
        fontsize=10.5,
        color=COLORS[0],
    )
    fig.text(
        0.049,
        0.079,
        f"展示 12 条参与边，以及局部 {len(local_edges)} 条正 PPMI 边中权重最高的 6 条。各边权按全图计算，窗口宽度为 {width}。",
        fontsize=10,
        color="#486075",
    )
    fig.text(
        0.049,
        0.033,
        "级联行号从 0 起。线宽在同一类边内随权重增大。",
        fontsize=9,
        color="#486075",
    )
    fig.savefig(out / "example.png", dpi=200)
    fig.savefig(out / "example.svg")
    plt.close(fig)
    return {
        "example_cascades": {c: cascades[c] for c in EXAMPLE},
        "local_positive_pairs": len(local_edges),
        "shown_ppmi": [
            {
                "users": p,
                "weight": uu[p],
                "windows": pairs[p],
                "distinct_cascades": support[p],
            }
            for p in featured
        ],
        "example_membership": {
            "user": u,
            "cascade": c,
            "df": df[u],
            "weight": uc[u, c],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "analysis/twitter/user_cascade"
    )
    args = parser.parse_args()
    if args.window < 2:
        parser.error("window must be at least 2")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        (f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"] if f in fonts),
        "sans-serif",
    )
    cascades = read_cascades()
    total, marg, pairs, support, df = count_windows(cascades, args.window)
    uu = {
        p: math.log(count * total / (marg[p[0]] * marg[p[1]]))
        for p, count in pairs.items()
        if count * total > marg[p[0]] * marg[p[1]]
    }
    uc = {
        (u, c): n / len(seq) * math.log(len(cascades) / (1 + df[u]))
        for c, seq in cascades.items()
        for u, n in Counter(seq).items()
    }
    edge_csv(
        out / "user_user.csv.gz",
        [
            "user_i",
            "user_j",
            "ppmi",
            "pair_windows",
            "pair_cascades",
            "windows_i",
            "windows_j",
        ],
        (
            (u, v, uu[u, v], pairs[u, v], support[u, v], marg[u], marg[v])
            for u, v in sorted(uu)
        ),
    )
    edge_csv(
        out / "user_cascade.csv.gz",
        ["user", "cascade", "tf_idf", "occurrences", "cascade_length", "user_df"],
        (
            (u, c, uc[u, c], n, len(seq), df[u])
            for c, seq in cascades.items()
            for u, n in Counter(seq).items()
        ),
    )
    overview(out, df, cascades, uu, uc)
    stats = {
        "scope": "all splits, observed + label; only participating users",
        "stride": 1,
        "window": args.window,
        "short_cascades": "one window",
        "log": "natural",
        "users": len(df),
        "cascades": len(cascades),
        "windows": total,
        "positive_ppmi_edges": len(uu),
        "membership_edges": len(uc),
        "positive_pairs_in_one_cascade": sum(support[p] == 1 for p in uu),
        "positive_pairs_in_one_window": sum(pairs[p] == 1 for p in uu),
        "users_in_one_cascade": sum(v == 1 for v in df.values()),
        "ppmi_median": float(np.median(list(uu.values()))),
        "tfidf_median": float(np.median(list(uc.values()))),
    }
    # The same user ID space and social-relation bit used by data_analyse.py.
    from scipy.sparse import load_npz

    social = load_npz(ROOT / "dataset/origin_data/twitter/graph.npz").tocoo()
    known_ties = {
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v, w in zip(social.row, social.col, social.data)
        if w & 1 and u != v and u in df and v in df
    }
    stats["positive_pairs_with_recorded_social_tie"] = sum(p in known_ties for p in uu)
    stats.update(local_plot(out, cascades, uu, uc, pairs, support, df, args.window))
    (out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=True))


if __name__ == "__main__":
    main()
