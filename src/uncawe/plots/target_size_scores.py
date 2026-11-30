r"""Plots of the accuracy and the intervals of the methods of E4.4 across $|U|$ and $|V|$ in the study ``target_size``
(work-plan card WP-28, E4.4 of ``docs/ext4_uncertainty_budget.md``).

Reads ``pairs`` of :mod:`uncawe.tables.target_size_scores` (LR, vanilla accuracy, every method scored against the
realised accuracy of each bag): per pair, method and size, the means over the bags (and over the $V$ seeds in E4.4b).

Figures (``--figures``), one per part, each with four panels (user's decision of 2026-11-25): in the first row the
absolute error (AE) of the point estimate and the Winkler score $W$ at $1-\alpha=0.95$, in the second row the amplitude
and the coverage of the interval; one line per method. The values and the bars follow the shift profile
(``plots/common.py:dataset_bars``): the classifiers of a dataset are averaged first (one, LR, in E4.4), then

- AE, $W$ and amplitude: the geometric mean over the datasets, with bars of $\pm1$ standard error over the datasets of
  the logarithms after removing each dataset's mean over the plotted methods and sizes (so the bars are slightly
  longer above the point than below it);
- coverage (which can be $0$): the arithmetic mean over the datasets on a linear axis, with bars of $\pm1$ standard
  error over the datasets of the values after removing each dataset's mean, and a dashed line at the nominal $0.95$.

Every vertical axis is linear (user's decision of 2026-11-25), with the labels AE, Winkler score (W until 2026-11-28),
Amplitude and Coverage.

The bars depend on the set of plotted methods, the points do not. Before 2026-11-25: two panels (AE, $W$), arithmetic
means over the pairs with bars of $\pm1$ standard error over the pairs. The methods are shifted sideways around each
size by ``DODGE`` times the spacing (in decades) between consecutive sizes, so that their bars do not overlap.

- ``u-scores`` (E4.4a): against $|U|$ (logarithmic), full $V$.
- ``v-scores`` (E4.4b): against the fraction of $V$ (logarithmic), $|U|=1000$, the ticks $100\%$, $70\%$
  ($1/\sqrt2$), $50\%$, $35\%$ ($1/(2\sqrt2)$) and $25\%$ (``LEVEL_TICKS``); until 2026-11-28 a level where a pair has a
  class with fewer than ``MIN_CLASS_COUNT`` validation instances had a grey tick label with $^*$, no longer marked
  (user's decision; the tables still flag it).
- ``times`` (since 2026-11-28, user's decision; on 2026-11-28 first ``u-times`` and ``v-times``, both times against one
  size): two panels, on the left the training time (the fit of a task, on $V$, with the selection of $\tau$ of the
  methods of WP-34) against the fraction of $V$ (E4.4b, $|U|=1000$), on the right the average test time per bag
  against $|U|$ (E4.4a, full $V$); means over the $V$ seeds of the times stored once per task
  (``tables/target_size.py:cost_table``), on a logarithmic vertical axis; each panel leaves out the methods not
  complete there; the times depend on the load of the machine during the runs.

A method without a finite value for every dataset and size of the figure (a run not yet complete) is left out of it,
with a warning (``complete_methods``, since 2026-11-28, user's decision). No figure title since 2026-11-28 (user's
decision).

``--without poker_hand`` draws the means over the datasets without ``poker_hand`` (the check of the Analysis of E4.4b).
``--exclude-methods`` leaves methods out of the figures (the paper draws AC, SQS-Hbs, BayCAP-Hf and BayCAP-KDEy with
$\tau$ selected inside the fit, as the E5.5 violins; ``uncawe/paper.py``). ``--times-include`` draws methods in the
times figure only, even when ``--exclude-methods`` names them (the paper adds SQS-H, ``SQS-H-KDEy``, to its times
figure; user's decision of 2026-11-30).

Output: ``<OUT_DIR>/uncawe/plots/target_size/<figure>/`` (``u_scores``, ``v_scores``).
"""

import os
import tempfile
from argparse import ArgumentParser, BooleanOptionalAction

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from uncawe import env
from uncawe.experiments.target_size import E44_LEVELS, E44_METHODS, EXPERIMENT
from uncawe.plots.common import METHOD_COLORS, dataset_bars, font_size, method_plot_label
from uncawe.tables.target_size_scores import CHECK_DATASET, compute, load_results, part_rows

FIGURES = {"u-scores": "a", "v-scores": "b", "times": None}
# on 2026-11-26 the SQS methods with PACC were left out by default, in favour of their KDEy versions (card WP-36); on
# 2026-11-27 no method (user's decision); since 2026-11-28 the KDEy versions are among E44_METHODS again but not drawn by default: the PACC versions are the
# SQS methods of main (user's decision of 2026-11-27)
DEFAULT_EXCLUDE = ("SQS-H-KDEy", "SQS-Hbs-KDEy", "PQ-KDEy")
# the order of the lines and of the legend: since 2026-11-28 (user's decision) that of the E5.5 violins
# (plots/binform_side_prior.py:METHOD_ORDER), AC, the SQS methods, then BayCAP; before, E44_METHODS
PLOT_ORDER = (
    "AC-LSB",
    "PQ",
    "PQ-KDEy",
    "SQS-H",
    "SQS-H-KDEy",
    "SQS-Hbs",
    "SQS-Hbs-KDEy",
    "SQS-B",
    "BayesCAP-Hf-real",
    "BayCAP-KDEy-h-inst",
    "BayCAP-KDEy-h-inst-cb",
    "BayesCAP-tcal",
    "BayesCAP-real-tcal",
    "BayesCAP-Hf-real-tcal",
    "BayCAP-KDEy-h-inst-cb-tcal-keep",
)
assert sorted(PLOT_ORDER) == sorted(E44_METHODS)
# the colours: the shared ones of plots/common.py since 2026-11-28 (user's decision: the same colour for a method in
# every figure of the paper); before, this figure had its own
# since 2026-11-28 (user's decision) every level as a percentage, the two irrational fractions rounded (70% and 35%)
LEVEL_TICKS = {
    "full": "100%",
    "1/sqrt2": "70%",
    "1/2": "50%",
    "1/(2sqrt2)": "35%",
    "1/4": "25%",
}
# rows of panels: (score, label, geometric mean with bars from the logarithms); every vertical axis is linear; the label
# of W is "Winkler score" since 2026-11-28 (user's decision; "W" before), and the time labels say "log scale"
PANELS = (
    (("ae", "AE", True), ("winkler", "Winkler score", True)),
    (("amplitude", "Amplitude", True), ("coverage", "Coverage", False)),
)
# the times figures (since 2026-11-28, user's request): the fitting time of a task and the mean time per bag, from
# the cost table of the module of the tables (tables/target_size.py:cost_table), on a logarithmic vertical axis since
# they differ by orders of magnitude between the methods
# since 2026-11-28 (user's decision) one figure, ``times``, in place of ``u-times`` and ``v-times`` (both panels against
# |U| or against the fraction of V): the training time against the fraction of V (part b) on the left, the average
# test time per bag against |U| (part a) on the right; (panel, part)
TIME_PANELS = (
    (("t_train", "Training time (s, log scale)", True), "b"),
    (("t_test_ave", "Avg. test time per bag (s, log scale)", True), "a"),
)
LOG_AXES = {"t_train", "t_test_ave"}
NOMINAL_COVERAGE = 0.95
NOMINAL_LINE = {"color": "0.4", "linewidth": 0.8, "linestyle": "--", "zorder": 1}
# sideways shift between consecutive methods, as a fraction of the spacing (in decades) between consecutive sizes
DODGE = 0.05
U_TICKS = (100, 300, 1000, 3000, 10000)


def subset_name(without: str | None) -> str:
    return "all" if without is None else f"without {without}"


def panel_scores(panels=PANELS) -> list[str]:
    return [score for row in panels for score, _, _ in row]


def time_pairs(cost: pd.DataFrame) -> pd.DataFrame:
    """The cost table (``tables/target_size_scores.py:compute``, per method, dataset, classifier, $|U|$ and level, the
    means over the $V$ seeds of ``t_train`` and ``t_test_ave``) as rows of ``pairs`` for ``dataset_rows``."""
    rows = cost.rename(columns={"t_train_mean": "t_train", "t_test_ave_mean": "t_test_ave"}).copy()
    rows["v_fraction"] = rows["v_level"].map(E44_LEVELS)
    rows["below_threshold"] = False
    return rows


def dataset_rows(pairs: pd.DataFrame, part: str, without: str | None = None, panels=PANELS) -> pd.DataFrame:
    """The rows of a part of E4.4 (``x`` the size that varies), without the dataset ``without``, with the scores of
    ``panels`` averaged over the classifiers of each dataset, and whether a pair of the dataset is flagged at that
    size."""
    rows = part_rows(pairs, part)
    if without is not None:
        rows = rows.loc[rows["dataset"] != without]
    scores = panel_scores(panels)
    return (
        rows.groupby(["method", "dataset", "x"], as_index=False)
        .agg(**{score: (score, "mean") for score in scores}, below_threshold=("below_threshold", "any"))
        .reset_index(drop=True)
    )


def complete_methods(rows: pd.DataFrame, methods: list[str], panels=PANELS) -> tuple[list[str], list[str]]:
    """The methods of ``methods`` with a finite value of every score of ``panels`` for every dataset and size of
    ``rows`` (those found for any of ``methods``), and the others; since 2026-11-28 (user's decision) the others are
    left out of the figure, so that a run not yet complete (e.g. E4.4b of part of the methods) does not stop it."""
    rows = rows.loc[rows["method"].isin(methods)]
    scores = panel_scores(panels)
    grid = pd.MultiIndex.from_product([sorted(rows["dataset"].unique()), sorted(rows["x"].unique())])
    kept, left_out = [], []
    for method in methods:
        part = rows.loc[rows["method"] == method]
        finite = part.loc[np.isfinite(part[scores].to_numpy(dtype=float)).all(axis=1)]
        present = pd.MultiIndex.from_frame(finite[["dataset", "x"]])
        (kept if grid.isin(present).all() else left_out).append(method)
    return kept, left_out


def _panel_rows(
    pairs: pd.DataFrame, part: str, without: str | None, exclude, panels, where: str
) -> tuple[pd.DataFrame, list[str]]:
    """The rows of ``dataset_rows`` of a part and the methods drawn there: in ``PLOT_ORDER``, without those of
    ``exclude`` and, with a warning, those without every dataset and size (``complete_methods``)."""
    rows = dataset_rows(pairs, part, without, panels)
    if rows.empty or rows["x"].nunique() < 2:
        raise RuntimeError(f"No results of {where} at two or more sizes.")
    methods = [m for m in PLOT_ORDER if m in set(rows["method"]) and m not in exclude]
    methods, left_out = complete_methods(rows, methods, panels)
    if left_out:
        print(f"{where}: left out, results not complete for every dataset and size: {', '.join(left_out)}")
    if not methods:
        raise RuntimeError(f"No method of {where} has results for every dataset and size.")
    rows = rows.loc[rows["method"].isin(methods)]
    if rows["x"].nunique() < 2:
        raise RuntimeError(f"No results of {where} at two or more sizes.")
    return rows, methods


def _draw_panel(ax, rows: pd.DataFrame, methods: list[str], panel: tuple, part: str, order: list[str]) -> None:
    """One panel: per method of ``methods``, the means and bars of ``plots/common.py:dataset_bars`` against $|U|$
    (part ``a``) or the fraction of $V$ (part ``b``); a method is shifted sideways by its position in ``order``."""
    name, label, geometric = panel
    sizes = np.sort(rows["x"].unique())
    step = float(np.median(np.diff(np.log10(sizes))))
    bars = dataset_bars(rows, name, "x", methods, log=geometric)
    for method in methods:
        i = order.index(method)
        line = bars.loc[bars["method"] == method].sort_values("x")
        shift = 10 ** (DODGE * step * (i - (len(order) - 1) / 2))
        y = line["value"].to_numpy()
        ax.errorbar(
            line["x"] * shift,
            y,
            yerr=[y - line["lower"].to_numpy(), line["upper"].to_numpy() - y],
            color=METHOD_COLORS.get(method, "black"),
            linewidth=1.4,
            marker="o",
            markersize=3.5,
            elinewidth=0.9,
            capsize=2.5,
            capthick=0.9,
        )
    ax.set_xscale("log")
    if name in LOG_AXES:
        ax.set_yscale("log")
    if name == "coverage":
        ax.axhline(NOMINAL_COVERAGE, **NOMINAL_LINE)
    ax.grid(which="major", color="#e5e5e5", linewidth=0.5)
    ax.tick_params(labelsize=font_size(7))
    ax.set_ylabel(label, fontsize=font_size(8))
    if part == "a":
        ticks = [size for size in U_TICKS if size in set(sizes)]
        ax.set_xticks(ticks, [str(size) for size in ticks])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("$|U|$", fontsize=font_size(8))
    else:
        ticks = {LEVEL_TICKS[level]: fraction for level, fraction in E44_LEVELS.items() if fraction in set(sizes)}
        # no mark on the levels where a pair has a small class since 2026-11-28 (user's decision)
        ax.set_xticks(list(ticks.values()), list(ticks))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("fraction of $V$", fontsize=font_size(8))


def _legend(fig, methods: list[str], n_rows: int) -> None:
    # the plot labels of plots/common.py since 2026-11-28 (user's decision); before, tables/target_size_scores.py:SHORT_LABELS
    handles = [
        Line2D([], [], color=METHOD_COLORS.get(m, "black"), marker="o", markersize=3.5, label=method_plot_label(m))
        for m in methods
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=font_size(8), frameon=False)
    # no figure title since 2026-11-28 (user's decision): the file name gives the figure and the subset of datasets
    fig.tight_layout(rect=(0, 0.1 / n_rows, 1, 1))


def plot_scores(pairs: pd.DataFrame, part: str, without: str | None = None, exclude=()):
    """One figure of a part of E4.4: AE and $W$ in the first row, amplitude and coverage in the second, against $|U|$
    (part ``a``) or the fraction of $V$ (part ``b``), one line per method with the means and bars of
    ``plots/common.py:dataset_bars``; the methods of ``exclude`` are not drawn, nor, with a warning, those without
    every dataset and size (``complete_methods``); no figure title since 2026-11-28 (user's decision)."""
    rows, methods = _panel_rows(pairs, part, without, exclude, PANELS, f"E4.4{part}")
    n_rows, n_cols = len(PANELS), len(PANELS[0])
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.4 * n_rows), squeeze=False)
    for r, panel_row in enumerate(PANELS):
        for ax, panel in zip(axes[r], panel_row):
            _draw_panel(ax, rows, methods, panel, part, methods)
    _legend(fig, methods, n_rows)
    return fig


def plot_times(times: pd.DataFrame, without: str | None = None, exclude=()):
    """The times of E4.4 in one figure (user's decision of 2026-11-28): on the left the training time against the
    fraction of $V$ (E4.4b, $|U|=1000$), on the right the average test time per bag against $|U|$ (E4.4a, full $V$),
    with ``times`` from ``time_pairs``; each panel as those of ``plot_scores``, with its own complete methods."""
    drawn = []
    for (name, label, geometric), part in TIME_PANELS:
        panel = ((name, label, geometric),)
        rows, methods = _panel_rows(times, part, without, exclude, (panel,), f"E4.4{part} ({name})")
        drawn.append((rows, methods, panel[0], part))
    order = [m for m in PLOT_ORDER if any(m in methods for _, methods, _, _ in drawn)]
    fig, axes = plt.subplots(1, len(drawn), figsize=(4.6 * len(drawn), 3.4), squeeze=False)
    for ax, (rows, methods, panel, part) in zip(axes[0], drawn):
        _draw_panel(ax, rows, methods, panel, part, order)
    _legend(fig, order, 1)
    return fig


def out_dir(figure: str) -> str:
    path = os.path.join(env.root_dir, "plots", EXPERIMENT, figure.replace("-", "_"))
    os.makedirs(path, exist_ok=True)
    return path


def generate_plots(args, pairs: pd.DataFrame | None = None, times: pd.DataFrame | None = None):
    """The figures of ``args.figures``; ``pairs`` and ``times`` (from ``time_pairs``) are computed from the stored
    results when ``pairs`` is not given."""
    if pairs is None:
        out = compute(load_results(datasets=args.datasets), split=False)
        pairs, times = out["pairs"], time_pairs(out["cost"])
    for name in args.figures:
        if name == "times" and times is None:
            print(f"{name} not drawn: no times given")
            continue
        try:
            if name == "times":
                exclude = [m for m in args.exclude_methods if m not in args.times_include]
                fig = plot_times(times, without=args.without, exclude=exclude)
            else:
                fig = plot_scores(pairs, FIGURES[name], without=args.without, exclude=args.exclude_methods)
        except RuntimeError as error:
            print(f"{name} not drawn: {error}")
            continue
        stem = os.path.join(out_dir(name), f"{EXPERIMENT}_{name}")
        if args.without is not None:
            stem = f"{stem}_without_{args.without}"
        if args.add_stem is not None:
            stem = f"{stem}_{args.add_stem}"
        for fmt in args.formats:
            fig.savefig(f"{stem}.{fmt}", dpi=args.dpi if fmt == "png" else None, bbox_inches="tight")
        plt.close(fig)
        print(f"plot generated: {stem}")


def parse_args(argv: list[str] | None = None):
    parser = ArgumentParser(description="Plots of the accuracy and intervals across |U| and |V| (E4.4, WP-28).")
    parser.add_argument("--figures", nargs="+", choices=tuple(FIGURES), default=list(FIGURES))
    parser.add_argument(
        "--without",
        nargs="?",
        const=CHECK_DATASET,
        default=None,
        choices=(CHECK_DATASET,),
        help=f"Means over the pairs without {CHECK_DATASET} (the check of E4.4b)",
    )
    # the paper leaves out SQS-B (user's decision of 2026-11-25) and the KDEy versions (uncawe/paper.py); DEFAULT_EXCLUDE
    # leaves out the KDEy versions since 2026-11-28 (on 2026-11-26 the PACC versions, on 2026-11-27 nothing)
    parser.add_argument(
        "--exclude-methods", nargs="*", choices=E44_METHODS, default=list(DEFAULT_EXCLUDE), help="Methods not drawn"
    )
    # methods drawn in the times figure only (user's decision of 2026-11-30: SQS-H in the paper's times figure)
    parser.add_argument(
        "--times-include",
        nargs="*",
        choices=E44_METHODS,
        default=[],
        help="Methods drawn in the times figure even when --exclude-methods names them",
    )
    parser.add_argument("--datasets", nargs="+", default=None, help="Restrict the datasets (default: every one found)")
    parser.add_argument("--svg", action=BooleanOptionalAction, default=True)
    # also pdf since 2026-11-24, for the paper folder (uncawe/paper.py)
    parser.add_argument("--pdf", action=BooleanOptionalAction, default=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--add-stem", default=None)
    args = parser.parse_args(argv)
    args.formats = ["png"] + (["svg"] if args.svg else []) + (["pdf"] if args.pdf else [])
    return args


def main():
    generate_plots(parse_args())


if __name__ == "__main__":
    main()
