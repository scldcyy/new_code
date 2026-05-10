from __future__ import annotations

from pathlib import Path
from shutil import copy2

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "img"
PNG_PATH = IMG_DIR / "SAMOGP_flowchart.png"
PDF_PATH = IMG_DIR / "SAMOGP_flowchart.pdf"
BACKUP_PATH = IMG_DIR / "SAMOGP_flowchart_legacy.png"


def _configure_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _box(ax, x: float, y: float, w: float, h: float, text: str, fontsize: int = 10, lw: float = 1.5) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=lw,
        edgecolor="black",
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="black")


def _group(ax, x: float, y: float, w: float, h: float, title: str) -> None:
    patch = Rectangle((x, y), w, h, linewidth=1.2, edgecolor="black", facecolor="none", linestyle="--")
    ax.add_patch(patch)
    ax.text(x + 0.01, y + h + 0.01, title, ha="left", va="bottom", fontsize=10, color="black")


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, text: str | None = None) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.4, shrinkA=4, shrinkB=4),
    )
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.012, text, ha="center", va="bottom", fontsize=9, color="black")


def main() -> None:
    _configure_fonts()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    if PNG_PATH.exists() and not BACKUP_PATH.exists():
        copy2(PNG_PATH, BACKUP_PATH)

    fig, ax = plt.subplots(figsize=(7.2, 10.0), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(Rectangle((0.03, 0.03), 0.94, 0.94, linewidth=1.6, edgecolor="black", facecolor="white"))

    _group(ax, 0.07, 0.41, 0.86, 0.48, "上层 TL-SAMPMOGP 搜索")
    _group(ax, 0.07, 0.19, 0.86, 0.15, "下层昂贵真实评估")
    _group(ax, 0.07, 0.07, 0.86, 0.08, "输出")

    _box(ax, 0.20, 0.91, 0.60, 0.05, "输入：真实评估预算、参考状态集、概念库与初始化规则", fontsize=10)
    _box(ax, 0.18, 0.80, 0.50, 0.065, "语法引导符号策略生成\n(加价树 + 补贴树)", fontsize=10)
    _box(ax, 0.18, 0.69, 0.50, 0.065, "语义描述子提取\n规则压缩与复杂度标注", fontsize=10)
    _box(ax, 0.18, 0.57, 0.50, 0.075, "代理集成预测与采集打分\nEHVI + cell gap + novelty - risk - complexity", fontsize=10)
    _box(ax, 0.18, 0.46, 0.50, 0.065, "选择真实评估批次\n新点评估 + 确认性复评估", fontsize=10)

    _box(ax, 0.73, 0.69, 0.16, 0.10, "语义 QD 档案\ncell occupancy\nelite rules", fontsize=9)
    _box(ax, 0.73, 0.49, 0.16, 0.10, "知识库 /\n热启动记忆", fontsize=9)

    _box(ax, 0.18, 0.24, 0.50, 0.07, "下层 SharedPPO / MARL 昂贵评估\nTransfer warm start", fontsize=10)
    _box(ax, 0.18, 0.12, 0.50, 0.065, "稳健统计与档案更新\n均值 / 方差、Pareto 档案、QD 档案", fontsize=10)
    _box(ax, 0.18, 0.08, 0.50, 0.045, "输出：可解释 Pareto 平台策略集", fontsize=10)

    _arrow(ax, 0.50, 0.91, 0.43, 0.865)
    _arrow(ax, 0.43, 0.80, 0.43, 0.755)
    _arrow(ax, 0.43, 0.69, 0.43, 0.645)
    _arrow(ax, 0.43, 0.57, 0.43, 0.525)
    _arrow(ax, 0.43, 0.46, 0.43, 0.31)
    _arrow(ax, 0.43, 0.24, 0.43, 0.185)
    _arrow(ax, 0.43, 0.12, 0.43, 0.125)

    _arrow(ax, 0.68, 0.72, 0.73, 0.74, "父代选择")
    _arrow(ax, 0.81, 0.69, 0.68, 0.61, "cell gap")
    _arrow(ax, 0.68, 0.50, 0.73, 0.54, "warm start")
    _arrow(ax, 0.81, 0.49, 0.68, 0.27, "策略快照")
    _arrow(ax, 0.68, 0.15, 0.73, 0.72, "更新")

    ax.annotate(
        "",
        xy=(0.18, 0.83),
        xytext=(0.18, 0.15),
        arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.2, connectionstyle="arc3,rad=0.55"),
    )
    ax.text(0.095, 0.49, "迭代搜索", rotation=90, ha="center", va="center", fontsize=10, color="black")

    fig.tight_layout(pad=0.5)
    fig.savefig(PNG_PATH, bbox_inches="tight", facecolor="white")
    fig.savefig(PDF_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(PNG_PATH)
    print(PDF_PATH)
    if BACKUP_PATH.exists():
        print(BACKUP_PATH)


if __name__ == "__main__":
    main()
