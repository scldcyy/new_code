from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ModuleNotFoundError:
    plt = None

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "code" / "grid_search_result"
FIGURE_PATH = ROOT / "img" / "ccga_sensitivity.png"
FIGURE_PDF_PATH = ROOT / "img" / "ccga_sensitivity.pdf"
CSV_PATH = ROOT / "code" / "chapter03_sensitivity_all.csv"
SUMMARY_PATH = ROOT / "code" / "chapter03_sensitivity_summary.txt"
TABLE_PATH = ROOT / "code" / "chapter03_sensitivity_table.tex"

TEST_PATTERN = re.compile(
    r"Testing M=([0-9]+(?:\.[0-9]+)?), C=([0-9]+(?:\.[0-9]+)?), E=([0-9]+(?:\.[0-9]+)?)"
)
COST_PATTERN = re.compile(r"BestCost=([0-9]+(?:\.[0-9]+)?)")
BEST_PATTERN = re.compile(
    r"Best Params Found: \{'mutationRate': ([0-9.]+), 'crossRate': ([0-9.]+), 'eliteRate': ([0-9.]+)\} with Cost: ([0-9.]+)"
)


def parse_results(path: Path) -> tuple[list[dict[str, float]], dict[str, float]]:
    rows: list[dict[str, float]] = []
    current: dict[str, float] | None = None
    best_overall: dict[str, float] = {}

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        test_match = TEST_PATTERN.search(raw_line)
        if test_match:
            current = {
                "mutation_rate": float(test_match.group(1)),
                "cross_rate": float(test_match.group(2)),
                "elite_rate": float(test_match.group(3)),
            }
            continue

        cost_match = COST_PATTERN.search(raw_line)
        if cost_match and current is not None:
            rows.append({**current, "best_cost": float(cost_match.group(1))})
            current = None
            continue

        best_match = BEST_PATTERN.search(raw_line)
        if best_match:
            best_overall = {
                "mutation_rate": float(best_match.group(1)),
                "cross_rate": float(best_match.group(2)),
                "elite_rate": float(best_match.group(3)),
                "best_cost": float(best_match.group(4)),
            }

    if not rows:
        raise RuntimeError(f"No experiment rows parsed from {path}")

    return rows, best_overall


def write_csv(rows: list[dict[str, float]], path: Path) -> None:
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            row["mutation_rate"],
            row["cross_rate"],
            row["elite_rate"],
        ),
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["mutation_rate", "cross_rate", "elite_rate", "best_cost"],
        )
        writer.writeheader()
        writer.writerows(ordered_rows)


def summarise_by(rows: list[dict[str, float]], key: str) -> list[dict[str, float]]:
    groups: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row["best_cost"])

    summary = []
    for value, costs in sorted(groups.items()):
        summary.append(
            {
                "value": value,
                "mean_cost": sum(costs) / len(costs),
                "min_cost": min(costs),
            }
        )
    return summary


def effect_span(rows: list[dict[str, float]], key: str) -> float:
    summary = summarise_by(rows, key)
    means = [item["mean_cost"] for item in summary]
    return max(means) - min(means)


def build_heatmap_matrix(
        rows: list[dict[str, float]],
        mutation_values: list[float],
        cross_values: list[float],
        elite_value: float,
) -> list[list[float]]:
    lookup = {
        (row["mutation_rate"], row["cross_rate"], row["elite_rate"]): row["best_cost"]
        for row in rows
    }
    matrix: list[list[float]] = []
    for mutation in mutation_values:
        matrix.append(
            [lookup[(mutation, cross, elite_value)] for cross in cross_values]
        )
    return matrix


def draw_figure(rows: list[dict[str, float]], best_overall: dict[str, float], png_path: Path, pdf_path: Path) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is not installed in the current Python environment")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
        }
    )

    mutation_values = sorted({row["mutation_rate"] for row in rows})
    cross_values = sorted({row["cross_rate"] for row in rows})
    elite_values = sorted({row["elite_rate"] for row in rows})

    fig = plt.figure(figsize=(7.8, 6.2), dpi=300, constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1])
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
    ]
    info_ax = fig.add_subplot(grid[1, 1])

    scaled_rows = [{**row, "best_cost": row["best_cost"] / 1000.0} for row in rows]
    scaled_best = {**best_overall, "best_cost": best_overall["best_cost"] / 1000.0}
    vmin = min(row["best_cost"] for row in scaled_rows)
    vmax = max(row["best_cost"] for row in scaled_rows)

    # 新增：计算颜色阈值，用于判断字体应该用黑色还是白色
    threshold = (vmin + vmax) / 2.0

    for ax, elite in zip(axes, elite_values):
        matrix = build_heatmap_matrix(scaled_rows, mutation_values, cross_values, elite)
        image = ax.imshow(matrix, cmap="YlGnBu_r", aspect="equal", vmin=vmin, vmax=vmax)
        ax.set_title(f"E = {elite:.2f}")
        ax.set_xticks(range(len(cross_values)))
        ax.set_xticklabels([f"{value:.2f}" for value in cross_values])
        ax.set_yticks(range(len(mutation_values)))
        ax.set_yticklabels([f"{value:.2f}" for value in mutation_values])
        ax.set_xlabel("Cross rate $C$")
        ax.set_ylabel("Mutation rate $M$")
        ax.set_xticks([x - 0.5 for x in range(1, len(cross_values))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(mutation_values))], minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

        for row_index, mutation in enumerate(mutation_values):
            for col_index, cross in enumerate(cross_values):
                value = matrix[row_index][col_index]
                # 新增：判断当前方块颜色深浅，动态设置字体颜色
                text_color = "white" if value < threshold else "black"

                ax.text(
                    col_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=text_color,  # 修改为动态颜色变量
                )

        if (
                scaled_best
                and elite == scaled_best["elite_rate"]
        ):
            best_row = mutation_values.index(scaled_best["mutation_rate"])
            best_col = cross_values.index(scaled_best["cross_rate"])
            ax.add_patch(
                Rectangle(
                    (best_col - 0.5, best_row - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#1f3c88",
                    linewidth=2.2,
                )
            )

    info_ax.axis("off")
    effect_order = sorted(
        (
            ("$M$", effect_span(rows, "mutation_rate")),
            ("$E$", effect_span(rows, "elite_rate")),
            ("$C$", effect_span(rows, "cross_rate")),
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    info_text = "\n".join(
        [
            "Global optimum",
            rf"$M={best_overall['mutation_rate']:.2f}$",
            rf"$C={best_overall['cross_rate']:.2f}$",
            rf"$E={best_overall['elite_rate']:.2f}$",
            rf"Cost$={scaled_best['best_cost']:.1f}\times 10^3$",
            "",
            "Marginal effect strength",
            " > ".join(item[0] for item in effect_order),
            "",
            "Darker color indicates",
            "lower cost.",
        ]
    )
    info_ax.text(
        0.05,
        0.92,
        info_text,
        va="top",
        ha="left",
        fontsize=12,
        linespacing=1.45,
        bbox={"facecolor": "#f6f8fb", "edgecolor": "#d7deea", "boxstyle": "round,pad=0.5"},
        transform=info_ax.transAxes,
    )

    cbar = fig.colorbar(image, ax=axes, fraction=0.045, pad=0.02)
    cbar.set_label(r"Best cost ($\times 10^3$)")
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def write_summary(
        rows: list[dict[str, float]],
        best_overall: dict[str, float],
        path: Path,
) -> None:
    summary_lines = []
    summary_lines.append("Best combination")
    summary_lines.append(
        f"M={best_overall['mutation_rate']:.2f}, "
        f"C={best_overall['cross_rate']:.2f}, "
        f"E={best_overall['elite_rate']:.2f}, "
        f"BestCost={best_overall['best_cost']:.2f}"
    )
    summary_lines.append("")

    for key, label in (
            ("mutation_rate", "Mutation rate"),
            ("cross_rate", "Cross rate"),
            ("elite_rate", "Elite rate"),
    ):
        summary_lines.append(label)
        for item in summarise_by(rows, key):
            summary_lines.append(
                f"  {item['value']:.2f}: mean={item['mean_cost']:.2f}, min={item['min_cost']:.2f}"
            )
        summary_lines.append("")

    path.write_text("\n".join(summary_lines).strip() + "\n", encoding="utf-8")


def write_table(rows: list[dict[str, float]], path: Path) -> None:
    sections = (
        ("mutation_rate", r"变异率 $M$"),
        ("cross_rate", r"交叉率 $C$"),
        ("elite_rate", r"精英保留率 $E$"),
    )

    lines = [
        r"\begin{tabular}{ccc}",
        r"\toprule",
        r"水平 & 平均最优成本 & 组内最小成本 \\",
        r"\midrule",
    ]

    for section_index, (key, label) in enumerate(sections):
        summary = summarise_by(rows, key)
        best_mean = min(item["mean_cost"] for item in summary)
        best_min = min(item["min_cost"] for item in summary)

        lines.append(rf"\multicolumn{{3}}{{c}}{{{label}}} \\")
        for item in summary:
            value_text = f"{item['value']:.2f}"
            mean_text = f"{item['mean_cost']:,.2f}"
            min_text = f"{item['min_cost']:,.2f}"
            if item["mean_cost"] == best_mean:
                mean_text = rf"\textbf{{{mean_text}}}"
                value_text = rf"\textbf{{{value_text}}}"
            if item["min_cost"] == best_min:
                min_text = rf"\textbf{{{min_text}}}"
            lines.append(
                rf"{value_text} & {mean_text} & {min_text} \\"
            )
        if section_index != len(sections) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows, best_overall = parse_results(INPUT_PATH)
    write_csv(rows, CSV_PATH)
    write_summary(rows, best_overall, SUMMARY_PATH)
    write_table(rows, TABLE_PATH)

    print(f"Wrote csv: {CSV_PATH}")
    print(f"Wrote summary: {SUMMARY_PATH}")
    print(f"Wrote table: {TABLE_PATH}")

    if plt is None:
        print("Skipped figure generation because matplotlib is not installed.")
    else:
        draw_figure(rows, best_overall, FIGURE_PATH, FIGURE_PDF_PATH)
        print(f"Wrote figure: {FIGURE_PATH}")
        print(f"Wrote figure: {FIGURE_PDF_PATH}")


if __name__ == "__main__":
    main()