# -*- coding: utf-8 -*-
"""
实验数据分析：读取 target_app 保存的 logs/*.csv，按条件分组统计并绘图（用于实验报告）。

每次 "开始测距 → 结束测距" 生成一个 session CSV，每一行是一次测距输出。
分组依据默认是 (真实距离 truth, 标签 label)；也可以按信号参数分组，例如：
  python analyze.py                                  # 距离/朝向实验：按 truth + label 分组
  python analyze.py --group chirp_dur                # 参数实验：按 chirp 时长分组
  python analyze.py --group volume --files logs/vol_*.csv
输出：
  终端打印 Markdown 表格（可直接贴进报告）
  figures/error_bar.png      各组绝对误差均值 ± 标准差
  figures/error_hist.png     各组绝对误差直方图
  figures/measured_vs_truth.png  测量值 vs 真实值（存在多个真实距离时）
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体：从系统已安装字体中自动挑选一个支持中文的
from matplotlib import font_manager

_CJK = ["PingFang SC", "PingFang HK", "Hiragino Sans GB", "Heiti SC", "STHeiti", "Arial Unicode MS",
        "Songti SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
        "WenQuanYi Micro Hei"]
_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [f for f in _CJK if f in _have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SERIES = "#257de0"      # 单一数据系列颜色
TEXT2 = "#666666"       # 次要文字 / 坐标轴
GRID = "#e6e6e6"

HERE = os.path.dirname(os.path.abspath(__file__))


def load(files):
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                r["_file"] = os.path.basename(f)
                rows.append(r)
    return rows


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="*", default=None, help="CSV 文件（默认 logs/*.csv）")
    ap.add_argument("--group", default="truth,label", help="分组列，逗号分隔")
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    args = ap.parse_args()

    files = args.files or sorted(glob.glob(os.path.join(HERE, "logs", "*.csv")))
    rows = [r for r in load(files) if r["truth"] not in ("", None)]
    if not rows:
        print("没有带真实距离(truth)的数据。请在 target_app 中填写 '真实距离' 后再测量。")
        return
    keys = [k.strip() for k in args.group.split(",") if k.strip()]

    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)

    def sort_key(k):
        return tuple((0, float(v)) if _isnum(v) else (1, v) for v in k)

    names, stats = [], []
    print(f"\n共 {len(files)} 个文件，{len(rows)} 条带真实值的测距结果\n")
    print("| 条件 | 重复次数(session) | 样本数 | 绝对误差均值 (cm) | 绝对误差方差 (cm²) | 平均误差(偏差) (cm) | 刷新率 (Hz) |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(groups, key=sort_key):
        g = groups[k]
        name = " / ".join(f"{v}m" if kk == "truth" else f"{kk}={v}" if kk != "label" else v
                          for kk, v in zip(keys, k) if v != "")
        d = np.array([float(r["dist_raw"]) for r in g])
        tr = np.array([float(r["truth"]) for r in g])
        ae = np.abs(d - tr)
        # 刷新率：每个 session 中 (输出次数-1) / 持续时间，再取平均
        fps, sess = [], defaultdict(list)
        for r in g:
            sess[r["_file"]].append(float(r["wall_time"]))
        for ts in sess.values():
            if len(ts) > 1 and ts[-1] > ts[0]:
                fps.append((len(ts) - 1) / (ts[-1] - ts[0]))
        st = dict(n=len(g), sessions=len(sess), mae=ae.mean(), var=ae.var(), std=ae.std(),
                  bias=(d - tr).mean(), fps=np.mean(fps) if fps else float("nan"),
                  ae=ae, truth=tr[0], meas_mean=d.mean(), meas_std=d.std())
        names.append(name)
        stats.append(st)
        print(f"| {name} | {st['sessions']} | {st['n']} | {st['mae'] * 100:.2f} | {st['var'] * 1e4:.2f} | "
              f"{st['bias'] * 100:+.2f} | {st['fps']:.1f} |")

    os.makedirs(args.out, exist_ok=True)

    # 图 1：各组绝对误差均值 ± 标准差
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(names) + 2), 4))
    x = np.arange(len(names))
    m = [s["mae"] * 100 for s in stats]
    e = [s["std"] * 100 for s in stats]
    ax.bar(x, m, width=0.55, color=SERIES, yerr=e, capsize=4,
           error_kw=dict(ecolor=TEXT2, elinewidth=1))
    for xi, v, ei in zip(x, m, e):
        ax.text(xi, v + ei, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=9, color="#191919")
    ax.set_xticks(x, names)
    ax.set_ylabel("绝对误差 (cm)")
    ax.set_title("各条件下测距绝对误差（均值 ± 标准差）", color="#191919")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "error_bar.png"), dpi=150)
    plt.close(fig)

    # 图 2：各组绝对误差直方图（小多图，统一横轴便于比较）
    n = len(stats)
    cols = min(3, n)
    rws = int(np.ceil(n / cols))
    hi = max(np.percentile(s["ae"], 99) for s in stats) * 100 + 1e-6
    fig, axs = plt.subplots(rws, cols, figsize=(4 * cols, 2.8 * rws), squeeze=False, sharex=True)
    for i, (name, s) in enumerate(zip(names, stats)):
        ax = axs[i // cols][i % cols]
        ax.hist(np.clip(s["ae"] * 100, 0, hi), bins=25, range=(0, hi), color=SERIES,
                edgecolor="white", linewidth=1)
        ax.set_title(f"{name}  (n={s['n']})", fontsize=10, color="#191919")
        ax.set_xlabel("绝对误差 (cm)")
        style(ax)
    for j in range(n, rws * cols):
        axs[j // cols][j % cols].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "error_hist.png"), dpi=150)
    plt.close(fig)

    # 图 3：测量值 vs 真实值（仅当存在多个真实距离）
    truths = sorted({s["truth"] for s in stats})
    if len(truths) > 1:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        lim = max(truths) * 1.15
        ax.plot([0, lim], [0, lim], color=TEXT2, linewidth=1, linestyle="--", label="理想 (y = x)")
        ax.errorbar([s["truth"] for s in stats], [s["meas_mean"] for s in stats],
                    yerr=[s["meas_std"] for s in stats], fmt="o", color=SERIES, markersize=7,
                    ecolor=SERIES, elinewidth=1.5, capsize=3, label="测量均值 ± 标准差")
        ax.set_xlabel("真实距离 (m)")
        ax.set_ylabel("测量距离 (m)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.legend(frameon=False)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "measured_vs_truth.png"), dpi=150)
        plt.close(fig)
    print(f"\n图已保存到 {os.path.relpath(args.out, HERE)}/")


def _isnum(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()
