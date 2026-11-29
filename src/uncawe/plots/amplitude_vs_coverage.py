r"""Coverage against amplitude of the intervals, one facet per method: each point is a pair (dataset, classifier), the
mean over its target bags; each score is against the realised table of the bag (``true_cts``).

The shading is a KDE of the points of each facet (``seaborn.kdeplot``): the regions that hold the shares
``--kde-mass`` of the density (default ``0.5 0.7 0.99``), with the bandwidth of Scott's rule scaled by
``--kde-bw-adjust`` (default ``0.75``); user's decision of 2026-11-25, which replaced seaborn's ten levels. Each facet
has a box with the means over the pairs shown of the Winkler score, amplitude and coverage (``--no-summary-box`` to
drop it). ``--exclude dataset:classifier`` leaves pairs out of the facets, of the KDE and of the box (default
``poker_hand:LR``, whose intervals are wider than the x range on several methods; ``--exclude`` with no value keeps
every pair).

Two views (``--views``, default both): ``linear``, the axes of the paper, and ``zoom``, both axes on scales that enlarge
the region around the nominal values (amplitude $0.05$, coverage $0.95$), $u=\log_{10}(1+A/a_0)$ and
$v=-\log_{10}(1+(1-C)/m_0)$, with the KDE computed on the transformed coordinates; the zoomed figure has the suffix
``_zoom``.

The default figures have one column per family of methods, each filled top to bottom (``PLOT_COLUMNS``, user's
decision of 2026-11-27): the baselines, the SQS methods and the BayCAP methods; the SQS column is one facet short, and
its empty cell holds the legend of the classifiers. With ``--methods``, the facets fill ``FACET_COL_WRAP`` columns row
by row, as before, and the legend is in an empty cell if there is one, on the right otherwise.

Two palettes (``--palettes``, default both; user's decision of 2026-11-27): ``methods``, each facet in the colour of its
method (``plots/common.py:METHOD_COLORS``), and ``single``, every facet in ``--single-color`` (default ``#E45756``,
also accepted without ``#``, since make passes ``ARGS`` through the shell), written with the suffix ``_single`` before
``_zoom``.
"""

import os
import tempfile
from argparse import ArgumentParser, BooleanOptionalAction
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from uncawe.config import CONFIDENCE_LEVEL, acc_from_ct
from uncawe.plots.common import (
    ACC_NAME,
    DEFAULT_DOMAIN,
    FACET_COL_WRAP,
    FACET_LEGEND_ANCHOR,
    FONT_SCALE,
    METHOD_COLORS,
    classifier_legend_handles,
    classifier_markers,
    fmt_tick,
    font_size,
    interval_metrics,
    load_main_results,
    method_plot_label,
    ordered_classifiers,
    plot_dir,
    safe_name,
)
from uncawe.tables.main import PMF_INTERVALS, _confidence_interval, _no_estimate

PLOT_NAME = "amplitude_vs_coverage"
# the methods of the main tables (tables/main.py:MAIN_METHODS, user's decision of 2026-11-09), one facet each, one
# column per family, top to bottom (user's decision of 2026-11-27, which also brought back BayCAP-pop, BayesCAP-tcal);
# from 2026-11-24 to 2026-11-27 without the population method (MAIN_METHODS_BEFORE_BAYESCAP), in the order of
# MAIN_METHODS, three facets per row; before 2026-11-09, DEFAULT_METHODS plus BayesCAP-real, BayesCAP-EB-real,
# BayesCAP-Hf-real, BayCAP-KDEy-h-real and BayCAP-KDEy-mlp-real
PLOT_COLUMNS = (
    ("DoC", "QuAcc_NxN", "O-LEAP", "AC-LSB"),
    # the SQS methods with KDEy since 2026-11-29 (user's decision; with PACC before), as in MAIN_METHODS
    ("SQS-H-KDEy", "SQS-Hbs-KDEy", "PQ-KDEy"),
    ("BayesCAP-tcal", "BayesCAP-real-tcal", "BayesCAP-Hf-real-tcal", "BayCAP-KDEy-h-inst-cb-tcal-keep"),
)
PLOT_METHODS = [method for column in PLOT_COLUMNS for method in column]
# facet name of an empty cell of the grid
BLANK = "_blank"
# the KDE regions and bandwidth, the box and the excluded pairs of the default figures (user's decision of 2026-11-25)
DEFAULT_KDE_MASS = [0.5, 0.7, 0.99]
DEFAULT_KDE_BW_ADJUST = 0.75
DEFAULT_EXCLUDE = ["poker_hand:LR"]
VIEWS = ("linear", "zoom")
PALETTES = ("methods", "single")
SINGLE_COLOR = "#E45756"
# zoom: amplitude and miscoverage below these values are drawn almost linearly, above them logarithmically
ZOOM_AMPLITUDE = 0.01
ZOOM_MISCOVERAGE = 0.02
ZOOM_X_TICKS = [0, 0.01, 0.05, 0.2, 0.5]
ZOOM_Y_TICKS = [1, 0.95, 0.9, 0.8, 0.6, 0.3, 0]
ZOOM_X_MAX = 0.8


def zoom_x(amplitude):
    return np.log10(1 + np.asarray(amplitude, dtype=float) / ZOOM_AMPLITUDE)


def zoom_y(coverage):
    # negative, so that coverage 1 is at the top
    return -np.log10(1 + (1 - np.asarray(coverage, dtype=float)) / ZOOM_MISCOVERAGE)


def kde_levels(masses: list[float]):
    """seaborn levels (iso-proportions of the density, from the lowest) of the regions holding ``masses``."""
    if not masses or not all(0 < m < 1 for m in masses):
        raise ValueError(f"--kde-mass values must be in (0, 1), got {masses}")
    return sorted(1 - m for m in masses) + [1.0]


def exclude_pairs(df: pd.DataFrame, pairs: list[str] | None) -> pd.DataFrame:
    """Drop the pairs given as ``dataset:classifier``."""
    if not pairs:
        return df
    keep = np.ones(len(df), dtype=bool)
    for pair in pairs:
        dataset, sep, classifier = pair.partition(":")
        if not sep:
            raise ValueError(f"--exclude takes dataset:classifier, got {pair!r}")
        keep &= ~((df["dataset"].astype(str) == dataset) & (df["classifier"].astype(str) == classifier)).to_numpy()
    return df.loc[keep, :]


def method_columns(methods: list[str]) -> list[tuple[str, ...]]:
    """The columns of the facets: ``PLOT_COLUMNS`` for the default methods, otherwise ``FACET_COL_WRAP`` columns
    filled row by row in the order given."""
    if list(methods) == PLOT_METHODS:
        return [tuple(column) for column in PLOT_COLUMNS]
    return [tuple(methods[c::FACET_COL_WRAP]) for c in range(min(FACET_COL_WRAP, len(methods)))]


def facet_layout(columns) -> list[str | None]:
    """The facets in the row-major order of the grid, with each column filled top to bottom; ``None`` is an empty
    cell, at the bottom of a column shorter than the others."""
    rows = max(len(column) for column in columns)
    return [column[r] if r < len(column) else None for r in range(rows) for column in columns]


def _plot_dir() -> str:
    return plot_dir(PLOT_NAME)


def _plot_stem(domain: str, acc_name: str, add_stem: str | None, zoom: bool = False, single: bool = False) -> str:
    filename = f"{safe_name(domain)}_{safe_name(acc_name)}"
    if add_stem is not None:
        filename += f"_{add_stem}"
    if single:
        filename += "_single"
    if zoom:
        filename += "_zoom"
    return os.path.join(_plot_dir(), filename)


def row_interval_metrics(method: str, true_acc: float, accs_range) -> tuple[float, float, float]:
    """Coverage, amplitude and Winkler score of one bag. The methods of ``tables/main.py:PMF_INTERVALS`` (``AC``,
    ``AC-LSB``, ``L-CBPE``, ``L-CBPE-LSB``) store the probability mass function of the number of correct predictions,
    so their interval is read from it as in the main tables; the other methods store samples."""
    if method not in PMF_INTERVALS:
        coverage, amplitude, winkler, _, _ = interval_metrics(true_acc, accs_range)
        return coverage, amplitude, winkler
    if _no_estimate(accs_range) or not np.isfinite(true_acc):
        return np.nan, np.nan, np.nan
    ci = _confidence_interval(accs_range, method)
    return ci.coverage(true_acc), ci.amplitude(), ci.winkler(true_acc)


def _ensure_interval_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    coverages = []
    amplitudes = []
    winklers = []

    for row in df.itertuples(index=False):
        true_acc = acc_from_ct(row.acc_name, row.true_cts, type="selection")
        coverage, amplitude, winkler = row_interval_metrics(str(row.method), true_acc, row.estim_acc_ranges)
        if not np.isfinite(coverage) or not np.isfinite(amplitude):
            coverages.append(np.nan)
            amplitudes.append(np.nan)
            winklers.append(np.nan)
            continue

        coverages.append(coverage)
        amplitudes.append(amplitude)
        winklers.append(winkler)

    df["coverage"] = coverages
    df["amplitude"] = amplitudes
    df["winkler"] = winklers
    return df.loc[np.isfinite(df["coverage"]) & np.isfinite(df["amplitude"]) & (df["amplitude"] >= 0), :]


def _load_plot_source(args) -> pd.DataFrame:
    df = load_main_results(args.domain, args.methods)
    if df.empty:
        raise RuntimeError(f"No results found for domain={args.domain!r} and methods={args.methods}")

    df = df.loc[df["acc_name"].astype(str) == ACC_NAME, :]
    if args.datasets:
        df = df.loc[df["dataset"].isin(args.datasets), :]
    if args.classifiers:
        df = df.loc[df["classifier"].isin(args.classifiers), :]
    df = exclude_pairs(df, getattr(args, "exclude", None))
    if df.empty:
        raise RuntimeError("No results left after applying filters.")

    df = _ensure_interval_metrics(df)
    if df.empty:
        raise RuntimeError("No finite coverage/amplitude rows available for plotting.")
    return df


def _aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["dataset", "classifier", "method"], observed=True, sort=False)
        .agg(
            mean_coverage=("coverage", "mean"),
            mean_amplitude=("amplitude", "mean"),
            mean_winkler=("winkler", "mean"),
        )
        .reset_index()
    )


def summary_text(data: pd.DataFrame) -> str:
    """Means over the pairs of ``data`` (one method) of the Winkler score, amplitude and coverage."""
    return (
        f"W = {data['mean_winkler'].mean():.3f}\n"
        f"A = {data['mean_amplitude'].mean():.3f}\n"
        f"C = {data['mean_coverage'].mean():.3f}"
    )


def _draw_facet(
    data: pd.DataFrame,
    sample_alpha: float,
    classifiers: list[str],
    x: str = "mean_amplitude",
    y: str = "mean_coverage",
    kde_kws: dict | None = None,
    summary_box: bool = False,
    color: str | None = None,
    **_,
):
    if data.empty:
        return

    method = str(data["method"].iloc[0])
    ax = plt.gca()
    sns.scatterplot(
        data=data,
        x=x,
        y=y,
        style="classifier",
        style_order=classifiers,
        markers=classifier_markers(classifiers),
        color=color or METHOD_COLORS.get(method, "#4C78A8"),
        alpha=sample_alpha,
        s=34,
        edgecolor=None,
        legend=False,
        ax=ax,
        zorder=2,
    )
    sns.kdeplot(
        data=data,
        x=x,
        y=y,
        color=color or METHOD_COLORS.get(method, "#4C78A8"),
        legend=False,
        ax=ax,
        zorder=3,
        alpha=sample_alpha - 0.2,
        fill=True,
        **(kde_kws or {}),
    )
    if summary_box:
        ax.text(
            0.97,
            0.03,
            summary_text(data),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=font_size(10),
            family="monospace",
            zorder=5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.9},
        )


def _plot(
    df: pd.DataFrame,
    domain: str,
    columns,
    sample_alpha: float,
    x_scale: str,
    formats: Iterable[str],
    dpi: int,
    add_stem: str,
    kde_kws: dict | None = None,
    summary_box: bool = False,
    zoom: bool = False,
    color: str | None = None,
):
    present = set(df["method"].astype(str))
    columns = [column for column in (tuple(m for m in col if m in present) for col in columns) if column]
    if not columns:
        return
    n_cols = len(columns)
    layout = facet_layout(columns)
    facets = [method if method is not None else f"{BLANK}{i}" for i, method in enumerate(layout)]

    sns.set_theme(style="whitegrid", context="notebook", font_scale=FONT_SCALE)
    classifiers = ordered_classifiers(df)
    # max_amplitude = df["mean_amplitude"].max(skipna=True)
    # xlim = (0, float(max_amplitude * 1.08 if max_amplitude > 0 else 1.0))
    xlim = (0, 0.55)

    grid = sns.FacetGrid(
        df,
        col="method",
        col_order=facets,
        col_wrap=n_cols,
        sharex=True,
        sharey=True,
        height=4.4,
        # aspect=0.74,
        aspect=1,
        despine=False,
    )
    if zoom:
        df = df.assign(zoom_x=zoom_x(df["mean_amplitude"]), zoom_y=zoom_y(df["mean_coverage"]))
        grid.data = df
    grid.map_dataframe(
        _draw_facet,
        sample_alpha=sample_alpha,
        classifiers=classifiers,
        x="zoom_x" if zoom else "mean_amplitude",
        y="zoom_y" if zoom else "mean_coverage",
        kde_kws=kde_kws,
        summary_box=summary_box,
        color=color,
    )
    grid.set_axis_labels("Amplitude", "Coverage")

    axes = list(grid.axes.flat)
    for ax, method in zip(axes, layout):
        if method is None:
            continue
        ax.set_title(method_plot_label(method), fontsize=font_size(14))
        if zoom:
            ax.set_xlim(float(zoom_x(0)) - 0.03, float(zoom_x(ZOOM_X_MAX)))
            ax.set_ylim(float(zoom_y(0)) - 0.04, float(zoom_y(1)) + 0.04)
            ax.set_xticks(zoom_x(ZOOM_X_TICKS))
            ax.set_xticklabels([fmt_tick(tick) for tick in ZOOM_X_TICKS])
            ax.set_yticks(zoom_y(ZOOM_Y_TICKS))
            ax.set_yticklabels([fmt_tick(tick) for tick in ZOOM_Y_TICKS])
            ax.axvline(float(zoom_x(1 - CONFIDENCE_LEVEL)), color="#333333", linestyle=":", linewidth=1.0, alpha=0.8)
            ax.axhline(float(zoom_y(CONFIDENCE_LEVEL)), color="#333333", linestyle=":", linewidth=1.0, alpha=0.8)
            ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.7)
            ax.tick_params(axis="both", labelsize=font_size(12))
            ax.xaxis.label.set_size(font_size(13))
            ax.yaxis.label.set_size(font_size(13))
            continue
        ax.set_xlim(*xlim)
        if x_scale == "symlog":
            ax.set_xscale("symlog", linthresh=0.05, linscale=1.0)
            x_ticks = [tick for tick in [0, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5] if tick <= xlim[1]]
            ax.set_xticks(x_ticks)
            ax.set_xticklabels([fmt_tick(tick) for tick in x_ticks])
        elif x_scale == "linear":
            x_ticks = [tick for tick in [0.05, 0.2, 0.4, 0.6] if tick <= xlim[1]]
            ax.set_xticks(x_ticks)
            ax.set_xticklabels([fmt_tick(tick) for tick in x_ticks])

        y_ticks = [0, 0.2, 0.4, 0.6, 0.8, 0.95]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([fmt_tick(tick) for tick in y_ticks])

        ax.set_ylim(0, 1.02)
        ax.axvline(1 - CONFIDENCE_LEVEL, color="#333333", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.axhline(CONFIDENCE_LEVEL, color="#333333", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.7)
        ax.tick_params(axis="both", labelsize=font_size(12))
        # if x_scale == "symlog":
        #     ax.tick_params(axis="x", labelrotation=35)
        #     for label in ax.get_xticklabels():
        #         label.set_ha("right")
        ax.xaxis.label.set_size(font_size(13))
        ax.yaxis.label.set_size(font_size(13))

    fig = grid.figure
    # fig.suptitle(f"{ACC_NAME} | amplitude vs coverage", fontsize=13)

    handles = classifier_legend_handles(classifiers)
    blanks = [i for i, method in enumerate(layout) if method is None]
    for i in blanks:
        # the facet above an empty cell is the bottom of its column: it shows the amplitude axis
        above = axes[i - n_cols]
        above.xaxis.set_tick_params(labelbottom=True)
        above.set_xlabel("Amplitude", fontsize=font_size(13))
        above.xaxis.label.set_visible(True)
        axes[i].set_title("")
        axes[i].set_axis_off()
    if blanks:
        axes[blanks[0]].legend(
            handles,
            classifiers,
            loc="center",
            bbox_to_anchor=(0.5, 0.42),
            title="Classifier",
            frameon=True,
            fontsize=font_size(13),
        )
    else:
        fig.legend(
            handles,
            classifiers,
            loc="upper left",
            bbox_to_anchor=FACET_LEGEND_ANCHOR,
            ncol=1,
            frameon=True,
            fontsize=font_size(12),
        )

    fig.tight_layout()
    fig.subplots_adjust(top=0.96, right=0.98 if blanks else 0.88, hspace=0.15)
    stem = _plot_stem(domain, ACC_NAME, add_stem, zoom, single=color is not None)
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", dpi=dpi if fmt.lower() == "png" else None)
    plt.close(fig)


def generate_plots(args):
    df = _aggregate_metrics(_load_plot_source(args))
    if df.empty:
        raise RuntimeError("No aggregated coverage/amplitude rows available for plotting.")

    kde_kws = {"bw_adjust": args.kde_bw_adjust, "levels": kde_levels(args.kde_mass)}
    for palette in args.palettes:
        for view in args.views:
            _plot(
                df,
                args.domain,
                method_columns(args.methods),
                args.alpha,
                args.x_scale,
                args.formats,
                args.dpi,
                args.add_stem,
                kde_kws=kde_kws,
                summary_box=args.summary_box,
                zoom=view == "zoom",
                color=args.single_color if palette == "single" else None,
            )
            print(f"plot generated: {args.domain}/{ACC_NAME} ({view}, {palette})")


def parse_args(argv=None):
    parser = ArgumentParser(description="Generate amplitude vs coverage plots from main experiment results.")
    parser.add_argument("--domain", default=DEFAULT_DOMAIN)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--classifiers", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=PLOT_METHODS)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--x-scale", choices=["symlog", "linear"], default="linear")
    parser.add_argument(
        "--kde-mass",
        nargs="+",
        type=float,
        default=DEFAULT_KDE_MASS,
        help="Shares of density held by the KDE regions",
    )
    parser.add_argument(
        "--kde-bw-adjust", type=float, default=DEFAULT_KDE_BW_ADJUST, help="Factor on the bandwidth of Scott's rule"
    )
    parser.add_argument(
        "--summary-box",
        action=BooleanOptionalAction,
        default=True,
        help="Means of W, A, C over the pairs shown, per facet",
    )
    parser.add_argument(
        "--exclude", nargs="*", default=DEFAULT_EXCLUDE, help="Pairs dataset:classifier to leave out (none: keep all)"
    )
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    parser.add_argument(
        "--palettes", nargs="+", choices=PALETTES, default=list(PALETTES), help="Colours by method, or one colour"
    )
    parser.add_argument("--single-color", default=SINGLE_COLOR, help="The colour of the single palette (hex)")
    parser.add_argument("--svg", action=BooleanOptionalAction, default=True)
    parser.add_argument("--pdf", action=BooleanOptionalAction, default=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--add-stem", default=None)
    args = parser.parse_args(argv)
    args.single_color = "#" + args.single_color.removeprefix("#")
    args.formats = ["png"]
    if args.svg:
        args.formats.append("svg")
    if args.pdf:
        args.formats.append("pdf")
    return args


def main():
    generate_plots(parse_args())


if __name__ == "__main__":
    main()
