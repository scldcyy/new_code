from __future__ import annotations

import csv
import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.basic_config import CONFIG


DEFAULT_POLICY_DIR = REPO_ROOT / "upper_exp_results_compare" / "TL-SAMPMOGP" / "seed_23_heatmaps_all" / "policy_09"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "tex" / "SCUT_thesis" / "img" / "tl_sampmogp_pricing_timeslices.png"
SELECTED_STEPS: Sequence[int] = (50, 80, 97, 150, 220, 280)


def _hex_vertices(hex_id: str) -> List[Tuple[float, float]]:
    boundary = h3.cell_to_boundary(hex_id)
    return [(float(lng), float(lat)) for lat, lng in boundary]


def _load_snapshot(policy_dir: Path, step: int) -> Tuple[str, List[str], List[float]]:
    path = policy_dir / f"coefficients_t_{step:03d}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Snapshot CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Snapshot CSV is empty: {path}")

    clock_time = rows[0]["clock_time"]
    hex_ids = [row["hex_id"] for row in rows]
    surge_values = [float(row["surge"]) for row in rows]
    return clock_time, hex_ids, surge_values


def _collection(hex_ids: Sequence[str], values: Sequence[float]) -> PolyCollection:
    polygons = [_hex_vertices(hex_id) for hex_id in hex_ids]
    collection = PolyCollection(
        polygons,
        array=values,
        cmap="YlOrRd",
        edgecolors=(1.0, 1.0, 1.0, 0.18),
        linewidths=0.15,
    )
    collection.set_clim(CONFIG["MIN_SURGE"], CONFIG["MAX_SURGE"])
    return collection


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compose a 2x3 pricing-timeslice figure from saved heatmap snapshots.")
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser


def main() -> None:
    args = _build_argparser().parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    last_collection = None

    for idx, (ax, step) in enumerate(zip(axes.flat, SELECTED_STEPS)):
        clock_time, hex_ids, surge_values = _load_snapshot(args.policy_dir, step)
        collection = _collection(hex_ids, surge_values)
        ax.add_collection(collection)
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        ax.set_title(f"({chr(97 + idx)}) {clock_time}", fontsize=12, pad=8)
        last_collection = collection

    if last_collection is None:
        raise RuntimeError("No snapshots were rendered.")

    cbar = fig.colorbar(
        last_collection,
        ax=axes,
        fraction=0.025,
        pad=0.02,
        shrink=0.95,
    )
    cbar.set_label("Pricing multiplier")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path, dpi=260, bbox_inches="tight")
    plt.close(fig)

    print(args.output_path)


if __name__ == "__main__":
    main()
