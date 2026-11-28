"""Ternary plots of the distance diagnostic ``predist`` (E6.1 of ``docs/ext6_sqs_s_design.md``): for one test bag, one
panel per distance with the true and estimated prevalences of the selected validation bags and of the test bag.

``experiments/predist.py`` draws every test bag while it runs (png and svg). ``python -m uncawe.plots.predist``
(``make run-plot-predist``) redraws chosen test bags from the stored results (``--samples dataset/classifier/sample_id``,
default ``PAPER_SAMPLES``, the three of the paper; user's decision of 2026-11-28) as pdf and png, under
``<OUT_DIR>/uncawe/plots/predist/<dataset>/``, with the names the experiment gives them. Every score is against the
realised table of the test bag.

Layout (user's decisions of 2026-11-29): no figure title; larger fonts (``*_FONTSIZE``), the vertex labels off the triangle (``VERTEX_LABELS``); panel titles L1, Hellinger, Jensen-Shannon; under each
panel AE, W, C (coverage of the bag, 0 or 1) and A (amplitude); legend ``LEGEND_LABELS``; the fill of the two target
markers half transparent.
"""

import os
import tempfile
from argparse import ArgumentParser
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cap.models.confidence import PrediQuant
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon

import uncawe.env as env
from uncawe.experiments.predist import _interval_metrics
from uncawe.experiments.predist_config import DEFAULT_QUANTIFIER, EXPERIMENT, METHOD_NAME, QUANTIFIERS
from uncawe.experiments.predist_io import load_existing, result_path

# the test bags of the paper (user's decision of 2026-11-28), all with LR on vanilla accuracy: the centre, where the
# quantifier is accurate and the three distances select the same bags; a vertex, where the quantifier is accurate but
# the neighbourhood of gamma=0.1 lies on one side of the target; a random point where the quantifier misses the target
PAPER_SAMPLES = ("academic-success/LR/0", "page_block/LR/1", "page_block/LR/4")
EXPERIMENT_FORMATS = ("png", "svg")
FIGURE_FORMATS = ("pdf", "png")
# panel titles and legend labels (user's decisions of 2026-11-29); the prevalences drawn are the true and the
# estimated ones of the selected validation bags and of the target (test) bag
DISTANCE_TITLES = {"l1": "L1", "hellinger": "Hellinger", "jensen-shannon": "Jensen-Shannon"}
LEGEND_LABELS = {
    "true val": "Selected bags (true)",
    "pred val": "Selected bags (estimated)",
    "true test": "Target bag (true)",
    "pred test": "Target bag (estimated)",
}
# opacity of the fill of the two target markers, so that both show where they overlap (outlines opaque)
TARGET_FILL_ALPHA = 0.5
# font sizes (user's decision of 2026-11-29)
TITLE_FONTSIZE = 17
VERTEX_FONTSIZE = 16
SCORE_FONTSIZE = 14
LEGEND_FONTSIZE = 14
# the vertex labels, each just off its vertex and anchored away from the triangle: offset, alignment
VERTEX_LABELS = (
    (r"$p_0$", (-0.025, -0.02), "right", "top"),
    (r"$p_1$", (0.025, -0.02), "left", "top"),
    (r"$p_2$", (0.0, 0.03), "center", "bottom"),
)


def _safe_name(name: str) -> str:
    return str(name).replace(os.sep, "__").replace(" ", "_")


def _plot_stem(dataset: str, classifier: str, acc_name: str, sample_id: int, method_name: str = METHOD_NAME) -> str:
    parent = os.path.join(env.root_dir, "plots", EXPERIMENT, dataset)
    os.makedirs(parent, exist_ok=True)
    filename = f"{_safe_name(acc_name)}_{_safe_name(classifier)}_{method_name}_{sample_id:02d}"
    return os.path.join(parent, filename)


def _ternary_xy(prevs: np.ndarray) -> np.ndarray:
    prevs = np.asarray(prevs, dtype=float)
    x = prevs[..., 1] + 0.5 * prevs[..., 2]
    y = (np.sqrt(3) / 2) * prevs[..., 2]
    return np.stack([x, y], axis=-1)


def _convex_hull(points: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(points) <= 2:
        return points
    points = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(origin, left, right):
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (left[1] - origin[1]) * (right[0] - origin[0])

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(tuple(point))
    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(tuple(point))
    return np.asarray(lower[:-1] + upper[:-1])


def _draw_simplex_panel(
    ax,
    distance: str,
    true_test_prev: np.ndarray,
    predicted_test_prev: np.ndarray,
    predicted_val_prevs: np.ndarray,
    true_val_prevs: np.ndarray,
    dist_max: float,
    acc_abs_error: float,
    ci_coverage: float,
    ci_amplitude: float,
    ci_winkler: float,
) -> None:
    triangle = _ternary_xy(np.eye(3))
    true_test_xy = _ternary_xy(true_test_prev.reshape(1, 3))[0]
    predicted_test_xy = _ternary_xy(predicted_test_prev.reshape(1, 3))[0]
    predicted_val_xy = _ternary_xy(predicted_val_prevs)
    true_val_xy = _ternary_xy(true_val_prevs)
    ax.add_patch(Polygon(triangle, closed=True, facecolor="white", edgecolor="black", linewidth=1.2))

    for points_xy, face_color, edge_color, label in (
        (true_val_xy, "#54A24B", "#347433", LEGEND_LABELS["true val"]),
        (predicted_val_xy, "#4C78A8", "#2F5F93", LEGEND_LABELS["pred val"]),
    ):
        ax.scatter(points_xy[:, 0], points_xy[:, 1], s=13, color=edge_color, alpha=0.50, label=label)
        hull = _convex_hull(points_xy)
        if len(hull) >= 3:
            ax.add_patch(
                Polygon(hull, closed=True, facecolor=face_color, edgecolor=edge_color, alpha=0.16, linewidth=1.0)
            )
        elif len(hull) == 2:
            ax.plot(hull[:, 0], hull[:, 1], color=edge_color, linewidth=1.0, alpha=0.8)

    ax.scatter(
        [true_test_xy[0]],
        [true_test_xy[1]],
        s=82,
        facecolor=to_rgba("#E45756", TARGET_FILL_ALPHA),
        edgecolor="black",
        linewidth=0.6,
        label=LEGEND_LABELS["true test"],
        zorder=5,
    )
    ax.scatter(
        [predicted_test_xy[0]],
        [predicted_test_xy[1]],
        s=82,
        facecolor=to_rgba("#F58518", TARGET_FILL_ALPHA),
        edgecolor="black",
        linewidth=0.6,
        marker="D",
        label=LEGEND_LABELS["pred test"],
        zorder=6,
    )
    for xy, (label, offset, ha, va) in zip(triangle, VERTEX_LABELS):
        ax.text(xy[0] + offset[0], xy[1] + offset[1], label, fontsize=VERTEX_FONTSIZE, ha=ha, va=va)

    ax.set_title(DISTANCE_TITLES.get(str(distance), str(distance)), fontsize=TITLE_FONTSIZE, pad=16)
    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, np.sqrt(3) / 2 + 0.08)
    ax.text(
        0.5,
        -0.08,
        f"AE={acc_abs_error:.3f}   W={ci_winkler:.3f}   C={ci_coverage:.0f}   A={ci_amplitude:.3f}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=SCORE_FONTSIZE,
    )
    ax.axis("off")


def _prev_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object:
        array = np.stack([np.asarray(item, dtype=float) for item in array])
    else:
        array = array.astype(float)
    return array.reshape(1, -1) if array.ndim == 1 else array


def _ensure_plot_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "acc_abs_error" not in df.columns:
        df["acc_abs_error"] = np.abs(df["true_acc"] - df["pred_acc"])
    if {"ci_coverage", "ci_amplitude", "ci_winkler"}.issubset(df.columns):
        return df
    metrics = [
        _interval_metrics(row.true_acc, row.interval_low, row.interval_high) for row in df.itertuples(index=False)
    ]
    df["ci_coverage"] = [coverage for coverage, _, _ in metrics]
    df["ci_amplitude"] = [amplitude for _, amplitude, _ in metrics]
    df["ci_winkler"] = [winkler for _, _, winkler in metrics]
    return df


def plot_grouped_sample(
    df: pd.DataFrame,
    dataset: str,
    classifier: str,
    acc_name: str,
    sample_id: int,
    method_name: str = METHOD_NAME,
    formats: tuple[str, ...] = EXPERIMENT_FORMATS,
) -> str | None:
    """Draw the panels of one test bag and save them in ``formats``; returns the path without extension, or ``None``
    when ``df`` has no row of ``sample_id``."""
    plot_df = _ensure_plot_metrics(df)
    rows = plot_df.loc[plot_df["sample_id"] == sample_id, :].copy()
    if rows.empty:
        return None
    rows["distance"] = pd.Categorical(rows["distance"], categories=list(PrediQuant.DISTANCES), ordered=True)
    rows = rows.sort_values("distance")
    fig, axes = plt.subplots(1, len(rows), figsize=(5.1 * len(rows), 4.8), squeeze=False)
    axes = axes[0]
    for ax, (_, row) in zip(axes, rows.iterrows()):
        _draw_simplex_panel(
            ax,
            row["distance"],
            _prev_array(row["actual_test_prev"])[0],
            _prev_array(row["predicted_test_prev"])[0],
            _prev_array(row["selected_val_prevs"]),
            _prev_array(row["selected_val_true_prevs"]),
            row["dist_max"],
            row["acc_abs_error"],
            row["ci_coverage"],
            row["ci_amplitude"],
            row["ci_winkler"],
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=LEGEND_FONTSIZE, markerscale=1.3)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.27, top=0.86)
    stem = _plot_stem(dataset, classifier, acc_name, sample_id, method_name)
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", **({"dpi": 180} if fmt == "png" else {}))
    plt.close(fig)
    return stem


# Compatibility with the former private helper name.
_plot_grouped_sample = plot_grouped_sample


def parse_sample(spec: str) -> tuple[str, str, int]:
    """``dataset/classifier/sample_id`` -> (dataset, classifier, sample_id)."""
    parts = spec.split("/")
    if len(parts) != 3 or not parts[2].isdigit():
        raise ValueError(f"expected dataset/classifier/sample_id, got {spec!r}")
    return parts[0], parts[1], int(parts[2])


def redraw(
    samples=PAPER_SAMPLES,
    domain: str = "classic",
    acc_name: str = "vanilla_accuracy",
    method_name: str = METHOD_NAME,
    formats: tuple[str, ...] = FIGURE_FORMATS,
) -> list[str]:
    """Redraw the test bags ``samples`` from the stored results; returns the paths without extension. A missing result
    file or test bag raises."""
    stems = []
    for spec in samples:
        dataset, classifier, sample_id = parse_sample(spec)
        path = result_path(domain, dataset, classifier, acc_name, method_name)
        df = load_existing(path)
        if df.empty:
            raise FileNotFoundError(f"No stored predist results of the current schema in {path}")
        stem = plot_grouped_sample(df, dataset, classifier, acc_name, sample_id, method_name, formats)
        if stem is None:
            raise ValueError(f"No test bag {sample_id} in {path}")
        stems.append(stem)
    return stems


def main(argv=None):
    parser = ArgumentParser(description="Redraw test bags of the predist diagnostic (E6.1) from the stored results.")
    parser.add_argument(
        "--samples", nargs="+", default=list(PAPER_SAMPLES), help="Test bags as dataset/classifier/sample_id"
    )
    parser.add_argument("--domain", default="classic")
    parser.add_argument("--acc-name", default="vanilla_accuracy")
    parser.add_argument("--quantifier", choices=list(QUANTIFIERS), default=DEFAULT_QUANTIFIER)
    args = parser.parse_args(argv)
    method_name = QUANTIFIERS[args.quantifier][0]
    for stem in redraw(args.samples, args.domain, args.acc_name, method_name):
        print(f"predist: {stem}.{{{','.join(FIGURE_FORMATS)}}}")


if __name__ == "__main__":
    main()
