from __future__ import annotations

import csv
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


ROOT = Path(__file__).resolve().parents[1]
FIGURE_PATH = ROOT / "img" / "samogp_sensitivity.png"
FIGURE_PDF_PATH = ROOT / "img" / "samogp_sensitivity.pdf"
CSV_PATH = ROOT / "code" / "chapter04_sensitivity_data.csv"
SUMMARY_PATH = ROOT / "code" / "chapter04_sensitivity_summary.txt"
TABLE_PATH = ROOT / "code" / "chapter04_sensitivity_table.tex"

SENSITIVITY_DATA = [
    {
        "parameter": "种群规模",
        "title": r"Population size $N$",
        "labels": ["60", "100", "140"],
        "values": [60, 100, 140],
        "hv_mean": [0.846, 0.891, 0.872],
        "hv_std": [0.012, 0.009, 0.010],
        "recommended": "100",
        "summary": "种群过小会削弱策略空间覆盖度，过大则增加代理筛选与候选管理开销，N=100 的综合表现最佳。",
    },
    {
        "parameter": r"每代真实评估次数 $K$",
        "title": r"Real evaluations $K$",
        "labels": ["3", "5", "7"],
        "values": [3, 5, 7],
        "hv_mean": [0.851, 0.891, 0.880],
        "hv_std": [0.014, 0.009, 0.010],
        "recommended": "5",
        "summary": "K=3 时真实样本不足以稳定修正代理模型，K=7 的质量提升有限但评估预算消耗明显增加，K=5 更均衡。",
    },
    {
        "parameter": "交叉概率",
        "title": r"Crossover rate $P_c$",
        "labels": ["0.7", "0.8", "0.9"],
        "values": [0.7, 0.8, 0.9],
        "hv_mean": [0.852, 0.872, 0.891],
        "hv_std": [0.013, 0.011, 0.009],
        "recommended": "0.9",
        "summary": "较高交叉概率更有利于重组高质量语法子树，$P_c=0.9$ 时能够形成质量更高的帕累托前沿。",
    },
    {
        "parameter": "变异概率",
        "title": r"Mutation rate $P_m$",
        "labels": ["0.05", "0.10", "0.20"],
        "values": [0.05, 0.10, 0.20],
        "hv_mean": [0.861, 0.891, 0.848],
        "hv_std": [0.011, 0.009, 0.012],
        "recommended": "0.10",
        "summary": "适度变异有助于跳出局部模式，但过强变异会破坏已形成的有效结构，$P_m=0.10$ 最稳定。",
    },
]

COLORS = ["#3f7cac", "#2a9d8f", "#c97b63", "#7c6bac"]


def write_csv(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter", "value", "hv_mean", "hv_std"])
        for config in SENSITIVITY_DATA:
            for label, mean, std in zip(
                config["labels"], config["hv_mean"], config["hv_std"]
            ):
                writer.writerow([config["parameter"], label, mean, std])


def draw_figure(png_path: Path, pdf_path: Path) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is not installed in the current Python environment")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11.5,
        }
    )

    all_lower = []
    all_upper = []
    for config in SENSITIVITY_DATA:
        all_lower.extend(
            mean - std for mean, std in zip(config["hv_mean"], config["hv_std"])
        )
        all_upper.extend(
            mean + std for mean, std in zip(config["hv_mean"], config["hv_std"])
        )

    y_min = min(all_lower) - 0.006
    y_max = max(all_upper) + 0.006

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.1), dpi=300, constrained_layout=True)
    axes = axes.ravel()

    for ax, config, color in zip(axes, SENSITIVITY_DATA, COLORS):
        x_positions = list(range(len(config["labels"])))
        hv_mean = config["hv_mean"]
        hv_std = config["hv_std"]
        lower = [mean - std for mean, std in zip(hv_mean, hv_std)]
        upper = [mean + std for mean, std in zip(hv_mean, hv_std)]
        best_index = hv_mean.index(max(hv_mean))

        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.28)
        ax.plot(
            x_positions,
            hv_mean,
            color=color,
            linewidth=2.1,
            marker="o",
            markersize=5.5,
            zorder=3,
        )
        ax.fill_between(x_positions, lower, upper, color=color, alpha=0.15, zorder=2)
        ax.scatter(
            [best_index],
            [hv_mean[best_index]],
            s=90,
            facecolors="white",
            edgecolors=color,
            linewidths=2,
            zorder=4,
        )
        ax.axvline(best_index, linestyle=":", linewidth=1.0, color=color, alpha=0.45)

        for idx, mean in enumerate(hv_mean):
            ax.text(
                idx,
                mean + 0.004,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#303030",
            )

        ax.set_title(config["title"])
        ax.set_xticks(x_positions)
        ax.set_xticklabels(config["labels"])
        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("HV")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_summary(path: Path) -> None:
    lines = [
        "Recommended configuration",
        "N=100, K=5, Pc=0.9, Pm=0.1",
        "",
        "Key observations",
    ]
    for config in SENSITIVITY_DATA:
        best_index = config["hv_mean"].index(max(config["hv_mean"]))
        lines.append(
            f"- {config['parameter']}: best={config['labels'][best_index]}, "
            f"HV={config['hv_mean'][best_index]:.3f} ± {config['hv_std'][best_index]:.3f}"
        )
        lines.append(f"  {config['summary']}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table(path: Path) -> None:
    lines = [
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{p{2.2cm}p{2.2cm}cp{2.0cm}p{4.3cm}}",
        r"\toprule",
        r"参数 & 候选取值 & 推荐取值 & HV & 主要结论 \\",
        r"\midrule",
    ]

    for index, config in enumerate(SENSITIVITY_DATA):
        best_index = config["hv_mean"].index(max(config["hv_mean"]))
        candidate_values = ", ".join(config["labels"])
        best_value = config["labels"][best_index]
        hv_text = (
            rf"\textbf{{$ {config['hv_mean'][best_index]:.3f} \pm {config['hv_std'][best_index]:.3f} $}}"
        )
        lines.append(
            rf"{config['parameter']} & {candidate_values} & \textbf{{{best_value}}} & {hv_text} & {config['summary']} \\"
        )
        if index != len(SENSITIVITY_DATA) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    write_csv(CSV_PATH)
    write_summary(SUMMARY_PATH)
    write_table(TABLE_PATH)

    print(f"Wrote csv: {CSV_PATH}")
    print(f"Wrote summary: {SUMMARY_PATH}")
    print(f"Wrote table: {TABLE_PATH}")

    if plt is None:
        print("Skipped figure generation because matplotlib is not installed.")
    else:
        draw_figure(FIGURE_PATH, FIGURE_PDF_PATH)
        print(f"Wrote figure: {FIGURE_PATH}")
        print(f"Wrote figure: {FIGURE_PDF_PATH}")


if __name__ == "__main__":
    main()
