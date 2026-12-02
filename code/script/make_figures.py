# -*- coding: utf-8 -*-
"""make_figures.py - 生成报告所需的全部图表（输出到 figures/）"""
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        break
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

C_MAIN = "#2f5d8a"
C_ACC = "#e07b39"
C_GREEN = "#4a8f6d"
C_GRAY = "#8a97a6"


def load(name):
    p = os.path.join(ROOT, name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------- 图1 训练损失与学习率
state = load("adapter_checkpoint/checkpoint-1250/trainer_state.json")
if state:
    hist = state["log_history"]
    steps = [e["step"] for e in hist if "loss" in e]
    losses = [e["loss"] for e in hist if "loss" in e]
    lrs = [e["learning_rate"] for e in hist if "learning_rate" in e]

    # 指数滑动平均，弱化 batch 噪声
    smooth, a = [], 0.75
    prev = losses[0]
    for v in losses:
        prev = a * prev + (1 - a) * v
        smooth.append(prev)

    fig, ax1 = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    ax1.plot(steps, losses, color=C_GRAY, lw=1.0, alpha=0.55, label="training loss (per log)")
    ax1.plot(steps, smooth, color=C_MAIN, lw=2.2, label="training loss (EMA)")
    ax1.set_xlabel("training step")
    ax1.set_ylabel("training loss", color=C_MAIN)
    ax1.grid(alpha=0.25, ls=":")
    ax1.set_xlim(0, max(steps) * 1.02)

    ax2 = ax1.twinx()
    ax2.plot(steps, lrs, color=C_ACC, lw=1.6, ls="--", label="learning rate")
    ax2.set_ylabel("learning rate", color=C_ACC)
    ax2.tick_params(axis="y", colors=C_ACC)
    ax2.set_ylim(0, max(lrs) * 1.15)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8, frameon=False)
    ax1.set_title("Qwen3-4B + LoRA 训练损失与学习率（2 epochs, 1250 steps）", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_loss_curve.png"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 图2 公开测试 PPL 学习曲线
lc = load("learning_curve.json")
if lc:
    x = [0] + [int(r["label"].split("-")[-1]) if r["label"].startswith("step") else 0 for r in lc[1:]]
    y = [r["overall_ppl"] for r in lc]
    labels = ["base" if i == 0 else f"step {x[i]}" for i in range(len(lc))]

    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)
    ax.plot(x, y, "-o", color=C_MAIN, lw=2.0, ms=6, mfc="white", mec=C_MAIN)
    for xi, yi in zip(x[1:], y[1:]):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=C_MAIN)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("public_test PPL (log scale)")
    ax.set_title("公开测试集困惑度随训练步数变化", fontsize=11)
    ax.grid(alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_ppl_curve.png"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 图3 三种策略 PPL 对比
lo = load("ppl_result.json")
base = load("ppl_base.json")
bl = load("baseline_results.json")
if lo and base:
    names, vals, colors = ["Qwen3-4B\nzero-shot（基座）"], [base["overall_ppl"]], [C_GRAY]
    if bl and "few_shot" in bl:
        names.append("Qwen3-4B\nfew-shot(3)（基座）")
        vals.append(bl["few_shot"]["overall_ppl"])
        colors.append(C_ACC)
    names.append("Qwen3-4B\n+ LoRA（本方案）")
    vals.append(lo["overall_ppl"])
    colors.append(C_MAIN)

    fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=160)
    bars = ax.bar(names, vals, color=colors, width=0.52, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=10, fontweight="bold", color="#22303f")
    ax.set_yscale("log")
    ax.set_ylabel("overall PPL (log scale)")
    ax.set_title("三种方案在 public_test 上的整体困惑度", fontsize=11)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_strategy_bar.png"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 图4 逐句 PPL 分布
if lo and base:
    groups, labels = [], []
    if bl and "zero_shot" in bl and bl["zero_shot"].get("per_sample_ppl"):
        groups.append(bl["zero_shot"]["per_sample_ppl"]); labels.append("zero-shot")
    elif base.get("per_sample_ppl"):
        groups.append(base["per_sample_ppl"]); labels.append("zero-shot")
    if bl and "few_shot" in bl and bl["few_shot"].get("per_sample_ppl"):
        groups.append(bl["few_shot"]["per_sample_ppl"]); labels.append("few-shot(3)")
    if lo.get("per_sample_ppl"):
        groups.append(lo["per_sample_ppl"]); labels.append("LoRA")

    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=160)
    parts = ax.violinplot(groups, showmedians=True, widths=0.75)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor([C_GRAY, C_ACC, C_MAIN][i])
        pc.set_alpha(0.55)
    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
        if key in parts:
            parts[key].set_color("#44515f")
            parts[key].set_linewidth(1.0)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("per-sample PPL (log)")
    ax.set_title("逐句困惑度分布（250 条测试样本）", fontsize=11)
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_ppl_dist.png"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 图5 数据方向与长度分布
train = load("data/train.json")
if train:
    dirs = {}
    lens = []
    for s in train:
        k = s["instruction"].split("\n")[0].strip()
        dirs[k] = dirs.get(k, 0) + 1
        lens.append(len(s["output"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=160,
                                   gridspec_kw={"width_ratios": [1, 1.5]})
    ks = list(dirs.keys())
    vs = [dirs[k] for k in ks]
    ax1.bar(["白话→文言" if "文言" in k and "白" not in k else "文言→白话" for k in ks],
            vs, color=[C_MAIN, C_ACC], width=0.5)
    for i, v in enumerate(vs):
        ax1.annotate(str(v), (i, v), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=8)
    ax1.set_title("训练集翻译方向分布", fontsize=10)
    ax1.set_ylabel("samples")
    ax1.grid(axis="y", alpha=0.25, ls=":")

    ax2.hist(lens, bins=40, color=C_GREEN, alpha=0.8)
    ax2.axvline(statistics.median(lens), color="#33475b", ls="--", lw=1.2)
    ax2.annotate(f"median={statistics.median(lens):.0f}", (statistics.median(lens), ax2.get_ylim()[1] * 0.9),
                 fontsize=7.5, color="#33475b")
    ax2.set_title("训练集译文长度分布（字符）", fontsize=10)
    ax2.set_xlabel("output length")
    ax2.grid(alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_data_stats.png"), bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 图6 Q3 模型对比
q3 = load("q3_result.json")
if q3 and lo:
    names = ["Qwen3-4B\n+ LoRA", "Llama3-Taiwan-8B\n+ LoRA"]
    vals = [lo["overall_ppl"], q3["overall_ppl"]]
    fig, ax = plt.subplots(figsize=(5.0, 3.1), dpi=160)
    bars = ax.bar(names, vals, color=[C_MAIN, "#7a4f9e"], width=0.45)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 5), ha="center",
                    fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("overall PPL")
    ax.set_title("Q3 Bonus：两模型 LoRA 微调后 PPL 对比", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_q3_compare.png"), bbox_inches="tight")
    plt.close(fig)

print("figures:", sorted(os.listdir(FIG)))
