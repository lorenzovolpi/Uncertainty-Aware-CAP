import os
import subprocess
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from cap.models.confidence import CentralPoissonInterval, ConfidenceInterval, PoissonConfidenceInterval
from matplotlib.colors import Normalize, rgb2hex
from scipy.stats import wilcoxon

import uncawe.env as env
from uncawe.config import CONFIDENCE_LEVEL, acc_from_ct, get_acc_names, get_method_names
from uncawe.experiments.methods import TCAL_VARIANTS
from uncawe.main import EXPERIMENT
from uncawe.pretrain.dataset import sort_datasets_by_size
from uncawe.results import Results
from uncawe.tables.common import METHOD_LATEX_LABELS, METHOD_LATEX_MACROS, TCAL_METHODS
from uncawe.util import decorate_dataset

# METRICS = ("acc_err", "coverage", "amplitude", "winkler")
METRICS = ("acc_err", "winkler")
LOWER_IS_BETTER = {"acc_err": True, "coverage": False, "amplitude": True, "winkler": True}
VALUE_FORMAT = "{:.3f}"
COLORMAP_SATURATION = 0.65
COLORMAP_LIGHTNESS = 0.35
CLASSIFIER_FILTER = ("LR", "kNN", "SVM", "MLP", "RF")
WORST_RGB = (233, 177, 174)
BEST_RGB = (172, 207, 173)
# WORST_RGB = (251, 160, 159) # old worst
# BEST_RGB = (154, 254, 154) # old best
# BEST_RGB = (138, 154, 91)
# BEST_RGB = (235, 215, 52)
WILCOXON_ALPHA = 0.01
# the colour scale of the main tables since 2026-11-27 (user's decision): from MAIN_BEST_RGB at the best mean of the
# row to white at one pooled standard deviation from it (before: BEST_RGB to white to WORST_RGB); MAIN_BEST_RGB was
# the green of the rank tables (tables/rank.py:BEST_RGB), then a lighter green (user's change of 2026-11-27); the
# coverage/amplitude table uses it too; the other tables that use _gradient_hex keep BEST_RGB and GRADIENT_END
# MAIN_BEST_RGB = (138, 154, 91)
MAIN_BEST_RGB = (197, 205, 173)
EMPTY_CELL = "\\multicolumn{1}{c}{-}"
COLOR_MINMAX = "minmax"
COLOR_SIGMA_ZSCORE = "sigma_zscore"
COLOR_BEST_TO_SIGMA = "best_to_sigma"
COLOR_THRESHOLD = "threshold"
GRADIENT_TO_WHITE = "white"
GRADIENT_TO_WORST = "worst"
GRADIENT_END = GRADIENT_TO_WORST
BEST_TO_SIGMA_FACTOR = 1.0
TABLE_COLUMN_SEP = "6pt"
# the box of each table in the documents: at most 0.8 of the text width and, so that a long table (e.g. 75 rows)
# fits one page with its caption, 0.85 of the text height (user's request of 2026-11-28); scaled down, never up
TABLE_BOX = "max width=0.8\\textwidth, max totalheight=0.85\\textheight"

METRIC_COLOR_STRATEGY = {
    # "acc_err": COLOR_MINMAX,
    "acc_err": COLOR_BEST_TO_SIGMA,
    "coverage": COLOR_THRESHOLD,
    "amplitude": COLOR_THRESHOLD,
    # "winkler": COLOR_SIGMA_ZSCORE,
    "winkler": COLOR_BEST_TO_SIGMA,
}

dataset_map = {
    "poker_hand": "poker-hand",
    "hand_digits": "hand-digits",
    "page_block": "page-block",
    "image_seg": "image-seg",
    "stanfordnlp__imdb": "imdb",
    "fancyzhx__yelp_polarity": "yelp-polarity",
    "stanfordnlp__sst2": "sst2",
    "fancyzhx__ag_news": "ag-news",
    "fancyzhx__dbpedia_14": "dbpedia-14",
    "community-datasets__yahoo_answers_topics": "yahoo-answers-topics",
    "yelp_reviews": "yelp-reviews",
    "ag_news-lt": "ag-news-lt",
    "dbpedia_14-lt": "dbpedia-14-lt",
    "ethz__food101": "food101",
}

metrics_map = {
    "acc_err": "$\\mathrm{AE}$",
    "coverage": "$\\mathcal{C}$",
    "amplitude": "$\\mathcal{A}$",
    "winkler": "$\\mathcal{W}$",
}


# the methods of the main tables (user's decision of 2026-11-09): the baselines and SQS methods of the paper without
# L-CBPE, and the Bayesian methods with the realised-table predictive only: BayCAP (E2.3), BayCAP-Hf (E2.8) and
# BayCAP-KDEy with an MLP as input classifier and a fixed rate matrix (E3.1); every other method stored in main is
# left out. Since FIX-2 (2026-11-10) the SQS-H of the paper is SQS-H and the variant with a bootstrap of the
# prevalence, called RQBS before, is SQS-Hbs; both are shown. Before, the tables showed the methods of the paper (L-CBPE and BayesCAP with the population pushforward
# included) plus BayesCAP-EB-real, BayesCAP-Hf-real, BayCAP-KDEy-h-real and BayCAP-KDEy-mlp-real. SQS-B (E3.3, card
# WP-18) is shown since 2026-11-13 (user's decision of 2026-11-10). BayCAP with the population pushforward
# (BayesCAP: its interval targets the population table C diag(pi), and main scores it against the realised table of
# the bag, true_cts) is shown again since 2026-11-23, for the moment, in the main and rank tables and the
# amplitude-vs-coverage plot (user's decision of 2026-11-23); MAIN_METHODS_BEFORE_BAYESCAP keeps the list without it
# for the error-split and coverage/amplitude tables. SQS-B is left out since 2026-11-24 (user's decision of 2026-11-24),
# also from the error-split and coverage/amplitude tables. Since E3.4 (card WP-31, user's decision of 2026-11-24) the
# BayCAP-KDEy of the tables is BayCAP-KDEy-h-inst (input classifier h, per-instance pushforward) in place of
# BayCAP-KDEy-mlp-real, whose results are invalidated. Since 2026-11-26 (user's decision) each BayCAP family is shown
# with its temperature calibrated per pair and metric on calibration bags (WP-34, stored methods of main): BayCAP-pop
# BayesCAP-tcal, BayCAP-sample BayesCAP-real-tcal, BayCAP-Hf BayesCAP-Hf-real-tcal and BayCAP-KDEy
# BayCAP-KDEy-h-inst-cb-tcal-keep, in place of BayesCAP, BayesCAP-real, BayesCAP-Hf-real and BayCAP-KDEy-h-inst
# (tau=1); the population method is still left out where BayesCAP was (MAIN_METHODS_BEFORE_BAYESCAP). SQS-H, SQS-Hbs
# and SQS-S are shown with KDEy as quantifier (SQS-H-KDEy, SQS-Hbs-KDEy, PQ-KDEy, card WP-36, with the plain labels)
# since 2026-11-29 (user's decision), as on 2026-11-26; from 2026-11-27 to 2026-11-28 with PACC (SQS-H, SQS-Hbs, PQ)
MAIN_METHODS = (
    "DoC",
    "QuAcc_NxN",
    "O-LEAP",
    "AC-LSB",
    "SQS-H-KDEy",
    "SQS-Hbs-KDEy",
    "PQ-KDEy",
    "BayesCAP-tcal",
    "BayesCAP-real-tcal",
    "BayesCAP-Hf-real-tcal",
    "BayCAP-KDEy-h-inst-cb-tcal-keep",
)
# the BayCAP-pop of MAIN_METHODS, left out of the error-split and coverage/amplitude tables (and of the coverage vs
# amplitude plot from 2026-11-24 to 2026-11-27)
MAIN_POPULATION_METHOD = "BayesCAP-tcal"
MAIN_METHODS_BEFORE_BAYESCAP = tuple(m for m in MAIN_METHODS if m != MAIN_POPULATION_METHOD)
EXCLUDED_METHODS = set(get_method_names()) - set(MAIN_METHODS)
# the baselines of the main tables, under "Baseline methods" and separated from the other methods by a vertical line;
# AC and CBPE with their two calibrators (E8.1, E8.3) are baselines of tables/ac_cbpe.py; since 2026-11-26 (user's
# decision) AC-LSB, the default AC (label "AC"), is also a baseline of the main tables, after LEAP, while the default
# CBPE (L-CBPE-LSB, label "CBPE") is not, as it runs only on the binary datasets
BASELINE_METHODS = ("DoC", "QuAcc_NxN", "O-LEAP", "AC", "AC-LSB", "L-CBPE", "L-CBPE-LSB")
# the reference of the win/tie/loss rows at the bottom of the main tables: AC (AC-LSB) since 2026-11-27, LEAP
# (O-LEAP) from 2026-11-24 (user's decisions); a table without the reference (AC-LSB estimates vanilla accuracy only,
# so the macro-F1 and macro-K tables) has no win/tie/loss rows, only the average rank
WTL_REFERENCE = "AC-LSB"


def ordered_method_names() -> list[str]:
    """The stored methods (``get_method_names``), each followed by its ``-tcal`` method, stored (WP-34,
    ``TCAL_VARIANTS``) or assembled (``TCAL_METHODS``), if any."""
    names = []
    for method in get_method_names():
        if method in TCAL_VARIANTS:
            continue
        names.append(method)
        names.extend(name for name, base in TCAL_VARIANTS.items() if base == method)
        names.extend(name for name, base in TCAL_METHODS.items() if base == method)
    return names


def table_method_names(include: tuple[str, ...] = ()) -> list[str]:
    """The methods of the main tables, plus the methods in ``include`` (stored methods, e.g. ``BayCAP-KDEy-h-real``,
    user's decision of 2026-11-24, or the ``-tcal`` methods of ``tables/tcal_methods.py``), in the order of
    :func:`ordered_method_names`, so that an included method sits next to its siblings."""
    return [method for method in ordered_method_names() if method in MAIN_METHODS or method in include]


def load_results(base_dir: str, acc: str, domain: str, classifiers: list[str], methods: list[str]) -> Results:
    """The stored rows of ``methods`` in ``base_dir``, plus those that make up the ``-tcal`` methods of ``methods``."""
    results = Results.load(
        base_dir=base_dir, acc_name=acc, domain=domain, filter_classifiers=classifiers, filter_methods=methods
    )
    if not any(method in TCAL_METHODS for method in methods):
        return results
    # imported here: tables/tcal_methods.py reads the tables of E5.3, which import this module
    from uncawe.tables.tcal_methods import with_tcal

    return with_tcal(results, base_dir, acc, domain, classifiers, methods)


# output subfolder of the main tables with included methods (--include), so that the main tables are not overwritten
EXTENDED_DIR = "extended"
# output subfolder of the main tables with an exact list of methods (--methods; user's request of 2026-11-27)
METHODS_DIR = "methods"
# the labels of BayCAP-KDEy-h-real and BayCAP-KDEy-mlp-real when both were shown, \bcapkdey{}-h and \bcapkdey{}-mlp
# (user's decision of 2026-11-24), were dropped by WP-31: \bcapkdey is now BayCAP-KDEy-h-inst, and the two cell
# pushforwards keep their own labels (tables/common.py:METHOD_LATEX_LABELS)


# the methods that store in estim_acc_ranges the probability mass function of the number of correct predictions of the
# bag (n+1 values) instead of performance samples, and the interval each reads from it: the highest-density interval of
# cap-ml for L-CBPE and the central interval for AC (E8.1 of docs/ext8_average_confidence.md, card WP-29). Before
# WP-29 every method was scored with the percentiles of estim_acc_ranges, which is wrong for a probability mass
# function; L-CBPE was then in no table, so no table changes. AC-LSB and L-CBPE-LSB (E8.3, card WP-32) read the
# interval of AC and of L-CBPE
PMF_INTERVALS = {
    "L-CBPE": PoissonConfidenceInterval,
    "AC": CentralPoissonInterval,
    "AC-LSB": CentralPoissonInterval,
    "L-CBPE-LSB": PoissonConfidenceInterval,
}


def get_acc_coverage(method: str, true_acc: float, accs_range: np.ndarray) -> float:
    if method in PMF_INTERVALS and _no_estimate(accs_range):
        return np.nan
    return _confidence_interval(accs_range, method).coverage(true_acc)


def get_acc_amplitude(method: str, accs_range: np.ndarray) -> float:
    if method in PMF_INTERVALS and _no_estimate(accs_range):
        return np.nan
    return _confidence_interval(accs_range, method).amplitude()


def get_acc_winkler(method: str, true_acc: float, accs_range: np.ndarray) -> float:
    arr = np.asarray(accs_range, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or not np.isfinite(true_acc):
        return np.nan

    return _confidence_interval(arr, method).winkler(true_acc)


def _no_estimate(accs_range) -> bool:
    """A method of ``PMF_INTERVALS`` stores a scalar NaN where it gives no estimate (e.g. macro-F1)."""
    return np.ndim(accs_range) == 0 and not np.isfinite(accs_range)


def _confidence_interval(accs_range: np.ndarray, method: str | None = None) -> ConfidenceInterval:
    if method in PMF_INTERVALS:
        return PMF_INTERVALS[method](np.asarray(accs_range, dtype=float), confidence_level=CONFIDENCE_LEVEL)
    return ConfidenceInterval(accs_range, confidence_level=CONFIDENCE_LEVEL)


def _ordered_columns(methods: list[str], metrics: tuple[str, ...]) -> pd.MultiIndex:
    return pd.MultiIndex.from_product([methods, metrics], names=["method", "metric"])


def _baseline_count(methods: list[str]) -> int:
    """Number of leading methods of ``methods`` that are baselines (they come first in ``MAIN_METHODS``)."""
    count = 0
    for method in methods:
        if method not in BASELINE_METHODS:
            break
        count += 1
    return count


# the mark of a value not significantly different from the best when tied_mark="dagger" (tables/sqs_kdey.py, user's
# decision of 2026-11-29; the main tables used it until 2026-11-27), after the number; the other non-empty cells of such a
# table end with PHANTOM_DAGGER_MARK, as wide, so that the centred numbers stay aligned (user's decision of 2026-12-01;
# the same marks as tables/rank.py)
DAGGER_MARK = "$^{\\dag}$"
PHANTOM_DAGGER_MARK = "\\phantom{$^\\dag$}"
TIED_MARKS = ("bold", "dagger")


def _apply_dagger_marks(table: pd.DataFrame, markers: pd.DataFrame) -> pd.DataFrame:
    """``DAGGER_MARK`` after each non-empty cell of ``table`` where ``markers`` is true, ``PHANTOM_DAGGER_MARK`` after
    the other non-empty cells."""
    marked = table.copy()
    for column in marked.columns:
        if column not in markers.columns:
            continue
        marked[column] = [
            value
            if not value or value == EMPTY_CELL
            else f"{value}{DAGGER_MARK if bool(marker) else PHANTOM_DAGGER_MARK}"
            for value, marker in zip(marked[column], markers[column])
        ]
    return marked


def _with_tied_best(markers: pd.DataFrame, mean: pd.DataFrame, groups: list[list[str]], metrics) -> pd.DataFrame:
    """``markers`` plus, on each row and in each group of methods, the best value whenever another value of the group
    is marked (not significantly different from it), so that a tie marks both sides (user's decision of 2026-11-29)."""
    marked = markers.copy()
    for metric in metrics:
        metric_values = mean.xs(metric, axis=1, level="metric")
        for group in groups:
            members = [m for m in group if m in metric_values.columns and (m, metric) in markers.columns]
            if not members:
                continue
            best = _best_mask(metric_values[members], metric, min_values=2)
            tied_rows = markers[[(m, metric) for m in members]].any(axis=1)
            for method in members:
                marked[(method, metric)] |= best[method] & tied_rows
    return marked


# plain centred columns (user's decision of 2026-12-01; until then siunitx S columns): every number of a column has the
# same number of decimals and digits, so centring keeps the decimal points aligned
NUMERIC_COLUMN = "c"


def _latex_column_format(
    methods: list[str],
    metrics: tuple[str, ...],
    index_columns: int = 1,
    numeric_columns: dict[str, str] | None = None,
    blocks: list[int] | None = None,
) -> str:
    """``numeric_columns`` overrides the column of some metrics (``tables/coverage_amplitude.py``); the
    methods of each metric are split by vertical lines into ``blocks`` (their sizes, in order; default
    :func:`_method_blocks`)."""
    metric_formats = []
    for metric in metrics:
        numeric_column = (numeric_columns or {}).get(metric, NUMERIC_COLUMN)
        groups = [numeric_column * count for count in _method_blocks(methods, blocks)]
        metric_formats.append("|".join(groups))
    return "l" * index_columns + "|".join(metric_formats)


def _method_blocks(methods: list[str], blocks: list[int] | None = None) -> list[int]:
    """The sizes of the blocks of method columns within a metric, separated by vertical lines: ``blocks`` if given,
    else the baselines and the other methods (each if not empty)."""
    if blocks is not None:
        if sum(blocks) != len(methods):
            raise ValueError(f"blocks {blocks} do not cover the {len(methods)} methods")
        return [count for count in blocks if count]
    baseline_count = _baseline_count(methods)
    return [count for count in (baseline_count, len(methods) - baseline_count) if count]


def _metric_cmidrules(index_columns: int, n_methods: int, n_metrics: int) -> str:
    """One ``\\cmidrule`` under each metric of the header, over its ``n_methods`` columns."""
    rules = []
    for idx in range(n_metrics):
        first = index_columns + 1 + idx * n_methods
        trim = "r" if idx < n_metrics - 1 else "l"
        rules.append(f"\\cmidrule({trim}){{{first}-{first + n_methods - 1}}}")
    return "".join(rules)


def _display_columns(methods: list[str], metrics: tuple[str, ...]) -> pd.MultiIndex:
    return pd.MultiIndex.from_product([metrics, methods], names=["metric", "method"])


def _to_display_column_order(df: pd.DataFrame, methods: list[str], metrics: tuple[str, ...]) -> pd.DataFrame:
    return df.swaplevel("method", "metric", axis=1).reindex(columns=_display_columns(methods, metrics))


def _format_mean_std(mean: pd.DataFrame, std: pd.DataFrame, show_std: bool = True) -> pd.DataFrame:
    formatted = pd.DataFrame("", index=mean.index, columns=mean.columns)

    for col in mean.columns:
        if show_std:
            formatted[col] = [
                EMPTY_CELL
                if pd.isna(m)
                else f"{_format_value(m)}"
                if pd.isna(s)
                else f"{_format_value(m)} $\\pm$ {_format_value(s)}"
                for m, s in zip(mean[col], std[col])
            ]
        else:
            formatted[col] = [EMPTY_CELL if pd.isna(m) else _format_value(m) for m in mean[col]]

    return formatted


def _format_value(value: float) -> str:
    return VALUE_FORMAT.format(value)


def _gradient_hex(value: float, vmin: float, vmax: float) -> str:
    if pd.isna(value):
        return ""

    if np.isclose(vmin, vmax):
        alpha = 1.0
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
        alpha = float(np.clip(norm(value), 0.0, 1.0))

    best = np.array(BEST_RGB).astype(float) / 256.0
    if GRADIENT_END == GRADIENT_TO_WORST:
        red, green, blue = _best_white_worst_rgb(alpha, best)
    else:
        red, green, blue = np.ones(3) * (1 - alpha) + best * alpha
    return rgb2hex((red, green, blue))


def _best_white_worst_rgb(alpha: float, best: np.ndarray) -> np.ndarray:
    worst = np.array(WORST_RGB).astype(float) / 256.0
    white = np.ones(3)
    if alpha < 0.5:
        return worst * (1 - 2 * alpha) + white * (2 * alpha)
    return white * (2 - 2 * alpha) + best * (2 * alpha - 1)


def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return rgb2hex(np.array(rgb).astype(float) / 256.0)


def _text_color(background: str) -> str:
    red = int(background[1:3], 16) / 255
    green = int(background[3:5], 16) / 255
    blue = int(background[5:7], 16) / 255
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "#f1f1f1" if luminance < 0.45 else "#000000"


def _sigma_zscore_hex(zscore: float) -> str:
    if pd.isna(zscore):
        return ""
    if zscore <= -1:
        return "#ffffff"
    if zscore >= 1:
        return _rgb_hex(BEST_RGB)
    return _gradient_hex(zscore, -1, 1)


def _metric_scores(values: pd.Series, metric: str) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    return -values if LOWER_IS_BETTER[metric] else values


def _minmax_gradient_colors(values: pd.Series, metric: str) -> pd.Series:
    scores = _metric_scores(values, metric)
    vmin = scores.min(skipna=True)
    vmax = scores.max(skipna=True)
    if pd.isna(vmin) or pd.isna(vmax):
        return pd.Series("", index=values.index)

    return scores.apply(lambda value: _gradient_hex(value, vmin, vmax))


def _sigma_zscore_gradient_colors(zscores: pd.Series) -> pd.Series:
    return zscores.apply(_sigma_zscore_hex)


def _best_to_sigma_gradient_colors(
    values: pd.Series,
    metric: str,
    sigma: float,
    factor: float = BEST_TO_SIGMA_FACTOR,
) -> pd.Series:
    scores = _metric_scores(values, metric)
    best_score = scores.max(skipna=True)
    if pd.isna(best_score):
        return pd.Series("", index=values.index)

    if pd.isna(sigma) or np.isclose(sigma, 0):
        return scores.apply(lambda value: "" if pd.isna(value) else _green_to_white_hex(1.0))

    worst_score = best_score - factor * sigma
    return scores.apply(
        lambda value: "" if pd.isna(value) else _green_to_white_hex((value - worst_score) / (best_score - worst_score))
    )


def _green_to_white_hex(alpha: float) -> str:
    """``MAIN_BEST_RGB`` at ``alpha=1``, white at ``alpha<=0``, linear in between (the scale of
    ``tables/rank.py:_rank_color``)."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    green = np.array(MAIN_BEST_RGB, dtype=float) / 255.0
    return rgb2hex(np.ones(3) * (1.0 - alpha) + green * alpha)


def _threshold_colors(values: pd.Series, metric: str) -> pd.Series:
    if metric == "coverage":
        return values.apply(lambda value: "" if pd.isna(value) else _rgb_hex(BEST_RGB) if value >= 0.95 else "#ffffff")
    if metric == "amplitude":
        return values.apply(lambda value: "" if pd.isna(value) else _rgb_hex(BEST_RGB) if value <= 0.05 else "#ffffff")

    return pd.Series("", index=values.index)


def _cell_styles(
    mean: pd.DataFrame,
    metrics: tuple[str, ...],
    sigma_zscores: pd.DataFrame | None = None,
    sigmas: pd.DataFrame | None = None,
    groups: list[list[str]] | None = None,
    tied: pd.DataFrame | None = None,
    group_colors: bool = False,
    bold: bool = True,
) -> pd.DataFrame:
    """The background colour of each cell (over the whole row) and the bold of the best value of each row, among all
    the methods or, with ``groups``, within each group of methods (a group with fewer than two values on a row has no
    bold there); with ``tied`` (cells not significantly different from the best, ``_significance_markers``), those
    cells are in bold too (user's decision of 2026-11-27, in place of the $^\\dagger$ marks). With ``groups`` and
    ``group_colors``, the colours are also per group: the best mean of each group full green (``MAIN_BEST_RGB``; all of
    them on a tie), the others white (``tables/sqs_kdey.py``, user's decision of 2026-11-29). ``bold=False``: no bold at
    all (``tied`` is then ignored)."""
    styles = pd.DataFrame("", index=mean.index, columns=mean.columns)

    for metric in metrics:
        metric_values = mean.xs(metric, axis=1, level="metric")

        if groups is not None and group_colors:
            for group in groups:
                _color_best(styles, metric_values, metric, group)
        else:
            for dataset, values in metric_values.iterrows():
                colors = _metric_colors(metric, values, dataset, sigma_zscores, sigmas)

                for method, color in colors.items():
                    if color:
                        styles.loc[dataset, (method, metric)] = (
                            f"background-color: {color}; color: {_text_color(color)};"
                        )

        if not bold:
            continue
        if groups is None:
            _bold_best(styles, metric_values, metric, list(metric_values.columns), min_values=1)
        else:
            for group in groups:
                _bold_best(styles, metric_values, metric, group, min_values=2)

    if tied is not None and bold:
        for column in styles.columns:
            if column[1] not in metrics or column not in tied.columns:
                continue
            for row in styles.index:
                if bool(tied.loc[row, column]) and "font-weight: bold" not in styles.loc[row, column]:
                    styles.loc[row, column] += " font-weight: bold;"

    return styles


def _best_mask(values: pd.DataFrame, metric: str, min_values: int) -> pd.DataFrame:
    """On each row of ``values`` with at least ``min_values`` values, the cells equal to the best (all of them on a
    tie)."""
    best_values = values.min(axis=1) if LOWER_IS_BETTER[metric] else values.max(axis=1)
    counts = values.notna().sum(axis=1)
    mask = pd.DataFrame(False, index=values.index, columns=values.columns)
    for row, best_value in best_values.items():
        if pd.isna(best_value) or counts[row] < min_values:
            continue
        mask.loc[row] = np.isclose(values.loc[row].to_numpy(dtype=float), best_value)
    return mask


def _color_best(styles: pd.DataFrame, metric_values: pd.DataFrame, metric: str, methods: list[str]):
    """Full green (``MAIN_BEST_RGB``) on the best value of ``metric`` among ``methods`` on each row where at least two
    of them have a value; the other cells stay white."""
    values = metric_values.reindex(columns=[m for m in methods if m in metric_values.columns])
    if values.empty:
        return
    green = _green_to_white_hex(1.0)
    mask = _best_mask(values, metric, min_values=2)
    for row in mask.index:
        for method in mask.columns[mask.loc[row].to_numpy()]:
            styles.loc[row, (method, metric)] = f"background-color: {green}; color: {_text_color(green)};"


def _bold_best(styles: pd.DataFrame, metric_values: pd.DataFrame, metric: str, methods: list[str], min_values: int):
    """Bold, on each row, the best value of ``metric`` among ``methods`` (all of them on a tie), where at least
    ``min_values`` of them have a value."""
    values = metric_values.reindex(columns=[m for m in methods if m in metric_values.columns])
    if values.empty:
        return
    mask = _best_mask(values, metric, min_values)
    for row in mask.index:
        for method in mask.columns[mask.loc[row].to_numpy()]:
            styles.loc[row, (method, metric)] += " font-weight: bold;"


def _metric_colors(
    metric: str,
    values: pd.Series,
    row_key,
    sigma_zscores: pd.DataFrame | None,
    sigmas: pd.DataFrame | None,
) -> pd.Series:
    strategy = METRIC_COLOR_STRATEGY.get(metric, COLOR_MINMAX)

    if strategy == COLOR_MINMAX:
        return _minmax_gradient_colors(values, metric)
    if strategy == COLOR_SIGMA_ZSCORE and sigma_zscores is not None:
        zscores = sigma_zscores.xs(metric, axis=1, level="metric").loc[row_key]
        return _sigma_zscore_gradient_colors(zscores)
    if strategy == COLOR_BEST_TO_SIGMA and sigmas is not None:
        sigma = sigmas.loc[row_key, metric] if row_key in sigmas.index and metric in sigmas.columns else np.nan
        return _best_to_sigma_gradient_colors(values, metric, sigma)
    if strategy == COLOR_THRESHOLD:
        return _threshold_colors(values, metric)

    return pd.Series("", index=values.index)


def _row_levels(df: pd.DataFrame) -> list[str]:
    return ["classifier", "dataset"] if "classifier" in df.columns else ["dataset"]


def _ordered_dataset_names(df: pd.DataFrame) -> list[str]:
    ordered = []

    for collection in ("uci_binary", "uci_multiclass"):
        datasets = list(dict.fromkeys(df.loc[df["collection"] == collection, "dataset"]))
        if datasets:
            ordered.extend(sort_datasets_by_size(collection, datasets, descending=True))

    ordered.extend(dataset for dataset in dict.fromkeys(df["dataset"]) if dataset not in ordered)
    return [decorate_dataset(dataset_map.get(dataset, dataset)) for dataset in ordered]


def _order_rows_by_dataset(index: pd.Index, rows: list, dataset_order: list[str] | None) -> list:
    if not dataset_order:
        return rows

    dataset_level = index.names.index("dataset") if isinstance(index, pd.MultiIndex) else None
    ordered_rows = []
    for dataset in dataset_order:
        if dataset_level is None:
            ordered_rows.extend(row for row in rows if row == dataset)
        else:
            ordered_rows.extend(row for row in rows if row[dataset_level] == dataset)
    ordered_rows.extend(row for row in rows if row not in ordered_rows)
    return ordered_rows


def _ordered_row_index(index: pd.Index, dataset_order: list[str] | None = None) -> pd.Index:
    if not isinstance(index, pd.MultiIndex):
        return pd.Index(_order_rows_by_dataset(index, list(index), dataset_order), name=index.name)

    if "classifier" not in index.names:
        return pd.MultiIndex.from_tuples(
            _order_rows_by_dataset(index, list(index), dataset_order),
            names=index.names,
        )

    classifier_level = index.names.index("classifier")
    ordered_rows = []
    for classifier in CLASSIFIER_FILTER:
        rows = [row for row in index if row[classifier_level] == classifier]
        ordered_rows.extend(_order_rows_by_dataset(index, rows, dataset_order))
    ordered_rows.extend(row for row in index if row not in ordered_rows)
    return pd.MultiIndex.from_tuples(ordered_rows, names=index.names)


def _as_row_key(key):
    return key if isinstance(key, tuple) else key


def _metric_sigma_context(
    df: pd.DataFrame,
    row_levels: list[str],
    mean: pd.DataFrame,
    methods: list[str],
    metrics: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    zscores = pd.DataFrame(np.nan, index=mean.index, columns=mean.columns)
    sigmas = pd.DataFrame(np.nan, index=mean.index, columns=metrics)

    available_metrics = [metric for metric in metrics if metric in df.columns]

    for key, group in df.groupby(row_levels, sort=False):
        row_key = _as_row_key(key)
        if row_key not in mean.index:
            continue

        for metric in available_metrics:
            if metric not in mean.columns.get_level_values("metric"):
                continue

            pooled_scores = _metric_scores(group[metric], metric)
            pooled_scores = pooled_scores[np.isfinite(pooled_scores)]
            if pooled_scores.empty:
                continue

            mu = pooled_scores.mean()
            sigma = pooled_scores.std(ddof=0)
            sigmas.loc[row_key, metric] = sigma

            for method in methods:
                mean_value = mean.loc[row_key, (method, metric)]
                if pd.isna(mean_value):
                    continue

                mean_score = -mean_value if LOWER_IS_BETTER[metric] else mean_value
                if pd.isna(sigma) or np.isclose(sigma, 0):
                    zscores.loc[row_key, (method, metric)] = 0.0
                else:
                    zscores.loc[row_key, (method, metric)] = (mean_score - mu) / sigma

    return zscores, sigmas


def _significance_markers(
    df: pd.DataFrame,
    row_levels: list[str],
    mean: pd.DataFrame,
    methods: list[str],
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    markers = pd.DataFrame(False, index=mean.index, columns=mean.columns)

    for key, group in df.groupby(row_levels, sort=False):
        row_key = _as_row_key(key)
        if row_key not in mean.index:
            continue

        group = group.copy()
        group["_sample_id"] = group.groupby("method", sort=False).cumcount()

        for metric in metrics:
            values = mean.xs(metric, axis=1, level="metric").loc[row_key]
            best_method = _best_method(values, metric, methods)
            if best_method is None:
                continue

            samples = group.pivot(index="_sample_id", columns="method", values=metric)
            if best_method not in samples:
                continue

            best_samples = pd.to_numeric(samples[best_method], errors="coerce")
            for method in methods:
                if method == best_method or method not in samples:
                    continue

                method_samples = pd.to_numeric(samples[method], errors="coerce")
                paired = pd.concat([best_samples, method_samples], axis=1).dropna()
                if paired.empty:
                    continue

                if _wilcoxon_not_significantly_different(paired.iloc[:, 0], paired.iloc[:, 1]):
                    markers.loc[row_key, (method, metric)] = True

    return markers


def _best_method(values: pd.Series, metric: str, methods: list[str]) -> str | None:
    values = values.reindex([m for m in methods if m in values.index]).dropna()
    if values.empty:
        return None

    best_value = values.min() if LOWER_IS_BETTER[metric] else values.max()
    best_methods = [method for method in methods if method in values.index and np.isclose(values[method], best_value)]
    return best_methods[0] if best_methods else None


def _wilcoxon_not_significantly_different(best_samples: pd.Series, method_samples: pd.Series) -> bool:
    differences = np.asarray(best_samples, dtype=float) - np.asarray(method_samples, dtype=float)
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return False
    if np.allclose(differences, 0):
        return True

    try:
        pvalue = wilcoxon(differences, alternative="two-sided").pvalue
    except ValueError:
        return False

    return bool(np.isfinite(pvalue) and pvalue >= WILCOXON_ALPHA)


def win_tie_loss(
    df: pd.DataFrame,
    row_levels: list[str],
    mean: pd.DataFrame,
    methods: list[str],
    metrics: tuple[str, ...],
    reference: str = WTL_REFERENCE,
) -> dict[tuple[str, str], tuple[int, int, int]]:
    """Per (method, metric), the numbers of rows (classifier and dataset) where the method wins, ties and loses against
    ``reference``: on each row, the two-sided Wilcoxon signed-rank test of the paired per-bag scores at level
    ``WILCOXON_ALPHA`` (the test of the bold ties); a significant difference is a win if the mean of the method is
    better (lower for AE and the Winkler score), a loss otherwise; no significant difference is a tie. Rows where
    either method has no score are left out. The reference itself gets no entry."""
    counts = {(method, metric): [0, 0, 0] for method in methods if method != reference for metric in metrics}
    for key, group in df.groupby(row_levels, sort=False):
        row_key = _as_row_key(key)
        if row_key not in mean.index:
            continue
        group = group.copy()
        group["_sample_id"] = group.groupby("method", sort=False).cumcount()
        for metric in metrics:
            samples = group.pivot(index="_sample_id", columns="method", values=metric)
            if reference not in samples:
                continue
            reference_samples = pd.to_numeric(samples[reference], errors="coerce")
            reference_mean = mean.loc[row_key, (reference, metric)]
            for method in methods:
                if method == reference or method not in samples:
                    continue
                method_mean = mean.loc[row_key, (method, metric)]
                paired = pd.concat([reference_samples, pd.to_numeric(samples[method], errors="coerce")], axis=1)
                paired = paired.dropna()
                if paired.empty or pd.isna(method_mean) or pd.isna(reference_mean):
                    continue
                if _wilcoxon_not_significantly_different(paired.iloc[:, 0], paired.iloc[:, 1]):
                    counts[(method, metric)][1] += 1
                elif (method_mean < reference_mean) == LOWER_IS_BETTER[metric]:
                    counts[(method, metric)][0] += 1
                else:
                    counts[(method, metric)][2] += 1
    return {key: tuple(value) for key, value in counts.items()}


def group_win_tie_loss(
    df: pd.DataFrame,
    row_levels: list[str],
    mean: pd.DataFrame,
    groups: list[list[str]],
    metrics: tuple[str, ...],
) -> dict[tuple[str, str], tuple[int, int, int]]:
    """Per (method, metric), the numbers of rows where the method wins, ties and loses against the other method of its
    group (groups of two methods; the test of :func:`win_tie_loss`), so the two methods of a group have mirrored
    counts. Groups of another size get no entry."""
    counts = {}
    for group in groups:
        if len(group) != 2:
            continue
        first, second = group
        wtl = win_tie_loss(df, row_levels, mean, group, metrics, reference=first)
        for metric in metrics:
            wins, ties, losses = wtl[(second, metric)]
            counts[(second, metric)] = (wins, ties, losses)
            counts[(first, metric)] = (losses, ties, wins)
    return counts


def average_ranks(mean: pd.DataFrame, methods: list[str], metrics: tuple[str, ...]) -> dict[tuple[str, str], float]:
    """Per (method, metric), the mean over the rows (classifier and dataset) of the rank of the method among the
    methods of the table by its mean score (1 = best; ties get the average rank; a method without a score on a row is
    left out of that row)."""
    ranks = {}
    for metric in metrics:
        values = mean.xs(metric, axis=1, level="metric").reindex(columns=methods).apply(pd.to_numeric, errors="coerce")
        row_ranks = values.rank(axis=1, method="average", ascending=LOWER_IS_BETTER[metric])
        for method in methods:
            ranks[(method, metric)] = float(row_ranks[method].mean(skipna=True))
    return ranks


def _lowest(values: dict[str, float], methods: list[str]) -> set[str]:
    """The methods of ``methods`` with the lowest finite value of ``values`` (all of them on a tie)."""
    finite = [values[m] for m in methods if np.isfinite(values[m])]
    if not finite:
        return set()
    return {m for m in methods if np.isfinite(values[m]) and np.isclose(values[m], min(finite))}


def _summary_lines(
    wtl: dict[tuple[str, str], tuple[int, int, int]] | None,
    ranks: dict[tuple[str, str], float],
    methods: list[str],
    metrics: tuple[str, ...],
    index_columns: int,
    reference: str = WTL_REFERENCE,
    versus: str | None = None,
    bold: bool = True,
    color_best: bool = False,
    color_groups: list[list[str]] | None = None,
) -> list[str]:
    """The rows under the results: the numbers of wins, ties and losses against ``reference`` (if computed), one row
    each (user's decision of 2026-11-24), and the average rank, the best of each metric in bold. ``versus`` replaces the name of the reference in the row labels
    (e.g. "partner" for :func:`group_win_tie_loss`); ``bold=False`` leaves the best average rank plain;
    ``color_best`` fills the best average rank of each metric with full green (``MAIN_BEST_RGB``, all of them on a tie),
    or, with ``color_groups``, the best within each group of methods (``tables/sqs_kdey.py``, user's decisions of
    2026-11-29)."""
    lines = ["\\midrule"]
    if wtl is not None:
        label = versus if versus is not None else METHOD_LATEX_LABELS.get(reference, reference)
        for position, outcome in enumerate(("Wins", "Ties", "Losses")):
            cells = [f"\\multicolumn{{{index_columns}}}{{l}}{{{outcome} vs {label}}}"]
            for metric in metrics:
                for method in methods:
                    counts = wtl.get((method, metric))
                    cells.append("--" if counts is None else f"{counts[position]}")
            lines.append(" & ".join(cells) + " \\\\")
    cells = [f"\\multicolumn{{{index_columns}}}{{l}}{{Avg.\\ rank}}"]
    green = f"\\cellcolor[HTML]{{{_green_to_white_hex(1.0).lstrip('#').upper()}}}"
    for metric in metrics:
        values = {method: ranks[(method, metric)] for method in methods}
        bold_best = _lowest(values, methods)
        colored = set()
        for group in color_groups if color_groups is not None else [methods]:
            colored |= _lowest(values, [m for m in group if m in values])
        for method in methods:
            value = values[method]
            if not np.isfinite(value):
                cells.append("--")
                continue
            color = green if color_best and method in colored else ""
            weight = "\\bfseries " if bold and method in bold_best else ""
            cells.append(f"{color}{weight}{value:.2f}")
    lines.append(" & ".join(cells) + " \\\\")
    return lines


def _results_latex_table(
    df: pd.DataFrame,
    metrics: tuple[str, ...] = METRICS,
    show_std: bool = True,
    dataset_order: list[str] | None = None,
    include: tuple[str, ...] = (),
    methods: list[str] | None = None,
    wtl: bool = True,
    groups: list[list[str]] | None = None,
    group_colors: bool = False,
    labels: dict[str, str] | None = None,
    family_header: bool = True,
    tied_mark: str = "bold",
    group_lines: bool = False,
    color_best_rank: bool = False,
) -> str:
    """LaTeX of a main table; the columns are the methods of the main tables plus ``include``, or ``methods`` in
    their order if given (``tables/ac_cbpe.py``), restricted to those with results in ``df``; ``wtl=False`` leaves out
    the rows of wins, ties and losses (``tables/binary.py``), keeping the average rank. In bold: the best mean of each
    row and the means not significantly different from it (two-sided Wilcoxon signed-rank test of the paired per-bag
    scores at ``WILCOXON_ALPHA``; user's decision of 2026-11-27, which drops the $^\\dagger$ marks). With ``groups``
    (lists of methods, user's request of 2026-11-27), the bold is computed within each group instead of over the whole
    row (e.g. the PACC and KDEy versions of each SQS method), and the rows of wins, ties and losses
    count, for each method of a group of two, the rows where it is significantly better than, not different from and
    worse than the other one; colours and average ranks stay over the row, unless ``group_colors`` (the best of each
    group full green, the others white). ``labels`` overrides ``METHOD_LATEX_LABELS`` in the header;
    ``family_header=False`` leaves out the row of "Baseline methods" and "Our methods" (``tables/sqs_kdey.py``).
    ``tied_mark="dagger"``: no bold; instead ``DAGGER_MARK`` after the values not significantly different from the
    best (of the row or of their group) and after that best too (``tables/sqs_kdey.py``; user's decision of
    2026-11-29, before the same day the best was unmarked). ``group_lines``: a vertical line after each group of
    methods instead of after the baselines (``tables/sqs_kdey.py``); ``color_best_rank``: the best average rank of each
    metric in full green, within each group with ``groups``."""
    if tied_mark not in TIED_MARKS:
        raise ValueError(f"tied_mark must be one of {TIED_MARKS}, not {tied_mark!r}")
    row_levels = _row_levels(df)
    stats = df.groupby(row_levels + ["method"], sort=False)[list(metrics)].agg(["mean", "std"])
    mean = stats.xs("mean", axis=1, level=1).unstack("method").swaplevel(0, 1, axis=1)
    std = stats.xs("std", axis=1, level=1).unstack("method").swaplevel(0, 1, axis=1)

    candidates = table_method_names(include) if methods is None else methods
    methods = [method for method in candidates if method in mean.columns.get_level_values("method")]
    columns = _ordered_columns(methods, metrics)
    rows = _ordered_row_index(mean.index, dataset_order)
    mean = mean.reindex(index=rows)
    std = std.reindex(index=rows)
    mean = mean.reindex(columns=columns)
    std = std.reindex(columns=columns)
    table = _format_mean_std(mean, std, show_std)
    if groups is None:
        significance_markers = _significance_markers(df, row_levels, mean, methods, metrics)
    else:
        groups = [[m for m in group if m in methods] for group in groups]
        significance_markers = pd.DataFrame(False, index=mean.index, columns=mean.columns)
        for group in groups:
            significance_markers |= _significance_markers(df, row_levels, mean, group, metrics)
    sigma_zscores, sigmas = _metric_sigma_context(df, row_levels, mean, methods, metrics)
    styles = _cell_styles(
        mean,
        metrics,
        sigma_zscores,
        sigmas,
        groups,
        tied=significance_markers,
        group_colors=group_colors,
        bold=tied_mark == "bold",
    )
    if tied_mark == "dagger":
        marked = _with_tied_best(significance_markers, mean, groups if groups is not None else [methods], metrics)
        table = _apply_dagger_marks(table, marked)
    # win/tie/loss against WTL_REFERENCE and average rank under the results (user's decision of 2026-11-24); with groups
    # of two methods, against the other method of the group (user's request of 2026-11-27)
    versus = None
    if groups is not None and wtl:
        wtl, versus = group_win_tie_loss(df, row_levels, mean, groups, metrics), "partner"
    else:
        wtl = win_tie_loss(df, row_levels, mean, methods, metrics) if wtl and WTL_REFERENCE in methods else None
    summary = _summary_lines(
        wtl,
        average_ranks(mean, methods, metrics),
        methods,
        metrics,
        len(row_levels),
        versus=versus,
        bold=tied_mark == "bold",
        color_best=color_best_rank,
        color_groups=groups,
    )
    blocks = None
    if group_lines and groups is not None:
        if [m for group in groups for m in group] != methods:
            raise ValueError("group_lines needs the groups to list the methods of the table in their order")
        blocks = [len(group) for group in groups]
    return _render_latex_table(
        table, styles, methods, metrics, row_levels, summary, labels=labels, family_header=family_header, blocks=blocks
    )


def _render_latex_table(
    table: pd.DataFrame,
    styles: pd.DataFrame,
    methods: list[str],
    metrics: tuple[str, ...],
    row_levels: list[str],
    summary_lines: list[str] | None = None,
    numeric_columns: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    family_header: bool = True,
    blocks: list[int] | None = None,
) -> str:
    """LaTeX of a table with (method, metric) columns: metric groups, Baseline/Our methods row, rotated names; the
    ``summary_lines`` (in display column order) go between the results and the closing rule; ``numeric_columns``
    overrides the column of some metrics."""
    table = _to_display_column_order(table, methods, metrics)
    styles = _to_display_column_order(styles, methods, metrics)
    latex_columns = _latex_display_columns(table.columns, labels)
    table.columns = latex_columns
    styles.columns = latex_columns

    latex = table.style.apply(lambda _: styles, axis=None).to_latex(
        column_format=_latex_column_format(methods, metrics, len(row_levels), numeric_columns, blocks),
        hrules=True,
        clines="skip-last;data",
        multicol_align="c|",
        convert_css=True,
    )
    # the metric name also over a single metric, as in the rank tables (one main table per metric since 2026-11-27)
    latex = _hide_latex_header_names(
        latex, methods, metrics, show_metric_names=True, family_header=family_header, blocks=blocks
    )
    if summary_lines:
        head, tail = latex.rsplit("\\bottomrule", 1)
        latex = head + "\n".join(summary_lines) + "\n\\bottomrule" + tail
    return latex


def _hide_latex_header_names(
    latex: str,
    methods: list[str],
    metrics: tuple[str, ...],
    show_metric_names: bool = True,
    family_header: bool = True,
    blocks: list[int] | None = None,
) -> str:
    lines = latex.splitlines()
    formatted = []
    skip_next_dataset_header = False

    for line in lines:
        if line.startswith("metric & "):
            if show_metric_names:
                formatted.append(_format_metric_header_separators(line.replace("metric & ", " & ", 1), len(metrics)))
                formatted.append(_metric_cmidrules(1, len(methods), len(metrics)))
                if family_header:
                    formatted.append(_method_family_header_line(1, methods, metrics))
                    formatted.append(_metric_cmidrules(1, len(methods), len(metrics)))
            skip_next_dataset_header = False
        elif line.startswith(" & metric & "):
            if show_metric_names:
                formatted.append(
                    _format_metric_header_separators(line.replace(" & metric & ", " &  & ", 1), len(metrics))
                )
                formatted.append(_metric_cmidrules(2, len(methods), len(metrics)))
                if family_header:
                    formatted.append(_method_family_header_line(2, methods, metrics))
                    formatted.append(_metric_cmidrules(2, len(methods), len(metrics)))
            skip_next_dataset_header = False
        elif line.startswith("method & "):
            formatted.append(
                _protect_numeric_header_cells(line.replace("method & ", " & ", 1), 1, methods, metrics, blocks)
            )
            skip_next_dataset_header = True
        elif line.startswith(" & method & "):
            formatted.append(
                _protect_numeric_header_cells(line.replace(" & method & ", " &  & ", 1), 2, methods, metrics, blocks)
            )
            skip_next_dataset_header = True
        elif skip_next_dataset_header and line.startswith("dataset & "):
            skip_next_dataset_header = False
        elif skip_next_dataset_header and line.startswith("classifier & dataset & "):
            skip_next_dataset_header = False
        else:
            formatted.append(line)
            skip_next_dataset_header = False

    return "\n".join(_drop_cmidrule_before_bottomrule(formatted)) + "\n"


def _drop_cmidrule_before_bottomrule(lines: list[str]) -> list[str]:
    cleaned = []
    for line in lines:
        if line.startswith("\\bottomrule") and cleaned and _is_horizontal_rule(cleaned[-1]):
            cleaned.pop()
        cleaned.append(line)
    return cleaned


def _is_horizontal_rule(line: str) -> bool:
    return line.startswith("\\cmidrule") or line.startswith("\\cline")


def _format_metric_header_separators(line: str, metric_count: int) -> str:
    # a single metric also passes: its multicolumn loses the closing vertical line of multicol_align="c|"
    if "\\multicolumn" not in line:
        return line

    pieces = line.split("\\multicolumn")
    for idx in range(1, len(pieces)):
        separator = "|" if idx < len(pieces) - 1 else ""
        pieces[idx] = pieces[idx].replace("{c|}", f"{{c{separator}}}", 1)
    return "\\multicolumn".join(pieces)


def _method_family_header_line(index_columns: int, methods: list[str], metrics: tuple[str, ...]) -> str:
    baseline_count = _baseline_count(methods)
    ours_count = len(methods) - baseline_count
    cells = [""] * index_columns

    for metric_idx, _ in enumerate(metrics):
        is_last_metric = metric_idx == len(metrics) - 1
        if baseline_count:
            baseline_align = "c|" if ours_count or not is_last_metric else "c"
            cells.append(f"\\multicolumn{{{baseline_count}}}{{{baseline_align}}}{{Baseline methods}}")
        if ours_count:
            ours_align = "c" if is_last_metric else "c|"
            cells.append(f"\\multicolumn{{{ours_count}}}{{{ours_align}}}{{Our methods}}")

    return " & ".join(cells) + " \\\\"


def _protect_numeric_header_cells(
    line: str,
    index_columns: int,
    methods: list[str],
    metrics: tuple[str, ...],
    blocks: list[int] | None = None,
) -> str:
    if " \\\\" not in line:
        return line

    body, suffix = line.rsplit(" \\\\", 1)
    cells = body.split(" & ")
    for idx in range(index_columns, len(cells)):
        cell = cells[idx].strip()
        if cell and not cell.startswith("\\multicolumn"):
            cell = f"\\rotatebox{{90}}{{{cell}}}"
            cells[idx] = (
                f"\\multicolumn{{1}}{{{_method_header_align(idx - index_columns, methods, metrics, _baseline_count(methods), blocks)}}}"
                f"{{{cell}}}"
            )
    return " & ".join(cells) + " \\\\" + suffix


def _method_header_align(
    position: int,
    methods: list[str],
    metrics: tuple[str, ...],
    baseline_count: int = 0,
    blocks: list[int] | None = None,
) -> str:
    """Alignment of a method header cell: a vertical line after the last method of each metric and, when
    ``baseline_count`` is positive and other methods follow, after the last baseline; with ``blocks`` (sizes of the
    blocks of methods), after the last method of each block instead."""
    method_count = len(methods)
    if method_count == 0:
        return "c"

    metric_index = position // method_count
    method_index = position % method_count
    is_last_method = method_index == method_count - 1
    is_last_metric = metric_index == len(metrics) - 1

    if is_last_method:
        return "c" if is_last_metric else "c|"
    if blocks is not None:
        return "c|" if method_index + 1 in np.cumsum(blocks)[:-1] else "c"
    if 0 < baseline_count < method_count and method_index == baseline_count - 1:
        return "c|"
    return "c"


def _escape_latex_text(text: str) -> str:
    return text.replace("_", "\\_")


def _latex_display_columns(columns: pd.Index, labels: dict[str, str] | None = None) -> pd.Index:
    if isinstance(columns, pd.MultiIndex):
        return pd.MultiIndex.from_tuples(
            (
                tuple(
                    _latex_display_column_value(value, columns.names[level], labels)
                    if isinstance(value, str)
                    else value
                    for level, value in enumerate(col)
                )
                for col in columns
            ),
            names=columns.names,
        )

    return _escape_latex_columns(columns)


def _latex_display_column_value(value: str, level_name: str | None, labels: dict[str, str] | None = None) -> str:
    if level_name == "metric":
        return metrics_map.get(value, _escape_latex_text(value))
    if level_name == "method":
        return _escape_latex_text({**METHOD_LATEX_LABELS, **(labels or {})}.get(value, value))
    return _escape_latex_text(value)


def _escape_latex_columns(columns: pd.Index) -> pd.Index:
    if isinstance(columns, pd.MultiIndex):
        return pd.MultiIndex.from_tuples(
            (tuple(_escape_latex_text(value) if isinstance(value, str) else value for value in col) for col in columns),
            names=columns.names,
        )

    return pd.Index(
        (_escape_latex_text(value) if isinstance(value, str) else value for value in columns),
        name=columns.name,
    )


def _results_latex_document(tables: list[tuple[str, str, str]]) -> str:
    lines = [
        "\\documentclass{article}",
        "\\usepackage[table]{xcolor}",
        "\\usepackage{adjustbox}",
        "\\usepackage{booktabs}",
        "\\usepackage{geometry}",
        "\\usepackage{graphicx}",
        "\\usepackage{multirow}",
        "\\geometry{margin=1in}",
        f"\\setlength{{\\tabcolsep}}{{{TABLE_COLUMN_SEP}}}",
        "",
        *METHOD_LATEX_MACROS,
        "",
        "\\begin{document}",
        "",
    ]

    for input_path, caption, label in tables:
        lines.extend(
            [
                "\\begin{table}[htbp]",
                "\\centering",
                f"\\caption{{{caption}}}",
                f"\\label{{{label}}}",
                f"\\begin{{adjustbox}}{{{TABLE_BOX}}}",
                f"\\input{{{input_path}}}",
                "\\end{adjustbox}",
                "\\end{table}",
                "",
            ]
        )

    lines.append("\\end{document}")
    return "\n".join(lines) + "\n"


def _ordered_classifiers(base_dir: str, domain: str, acc: str) -> list[str]:
    acc_dir = os.path.join(base_dir, domain, acc)
    classifiers = set()

    if not os.path.isdir(acc_dir):
        return []

    for dataset in os.scandir(acc_dir):
        if not dataset.is_dir():
            continue
        classifiers.update(classifier.name for classifier in os.scandir(dataset.path) if classifier.is_dir())

    return [classifier for classifier in CLASSIFIER_FILTER if classifier in classifiers]


def _selected_metrics(pargs) -> tuple[str, ...]:
    if pargs.metrics is None:
        return METRICS

    unknown_metrics = [metric for metric in pargs.metrics if metric not in METRICS]
    if unknown_metrics:
        raise ValueError(f"Unknown metrics: {', '.join(unknown_metrics)}. Available metrics: {', '.join(METRICS)}.")

    return tuple(metric for metric in METRICS if metric in pargs.metrics)


def _included(pargs) -> tuple[str, ...]:
    include = tuple(getattr(pargs, "include", None) or ())
    unknown = [method for method in include if method not in ordered_method_names()]
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(unknown)}")
    return include


def _selected_groups(pargs) -> list[list[str]] | None:
    """The groups of ``--groups`` (each a comma-separated list of methods), or ``None``."""
    groups = getattr(pargs, "groups", None)
    return [group.split(",") for group in groups] if groups else None


def _selected_methods(pargs) -> list[str] | None:
    """The exact columns of ``--methods``, in their order, or the methods of ``--groups`` in their order (``None``
    without either: the main-table methods plus ``--include``)."""
    methods = getattr(pargs, "methods", None)
    groups = _selected_groups(pargs)
    if groups is not None:
        if methods:
            raise ValueError("--methods and --groups are exclusive.")
        methods = [method for group in groups for method in group]
    if not methods:
        return None
    if _included(pargs):
        raise ValueError("--methods and --include are exclusive.")
    unknown = [method for method in methods if method not in ordered_method_names()]
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(unknown)}")
    return list(methods)


def _table_dir(pargs) -> str:
    if pargs.table_dir is not None:
        return pargs.table_dir
    base = os.path.join(env.root_dir, "tables", "main")
    if _selected_methods(pargs) is not None:
        return os.path.join(base, METHODS_DIR)
    return os.path.join(base, EXTENDED_DIR) if _included(pargs) else base


def drop_methods_without_estimates(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` without the methods that have no finite ``acc_err`` (no estimate on any bag), e.g. ``AC-LSB`` on
    macro-F1 and macro-K, so that the tables of those measures show no empty column."""
    finite = pd.to_numeric(df["acc_err"], errors="coerce").notna()
    keep = set(df.loc[finite, "method"])
    return df.loc[df["method"].isin(keep), :]


def load_table_frame(
    main_base_dir: str,
    domain: str,
    acc: str,
    classifiers: list[str],
    include: tuple[str, ...] = (),
    methods: list[str] | None = None,
    collections: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """The per-bag scores of the main-table methods plus ``include``, or of ``methods`` if given (AE, coverage,
    amplitude and Winkler score of the realised accuracy, from ``true_cts``), with the display names of the datasets
    and their order; with ``collections`` (e.g. ``("uci_binary",)``), only the datasets of those collections."""
    names = table_method_names(include) if methods is None else list(methods)
    df = load_results(main_base_dir, acc, domain, classifiers, names).df
    if collections is not None:
        df = df.loc[df["collection"].isin(collections), :]
    results = Results(drop_methods_without_estimates(df))
    dataset_order = _ordered_dataset_names(results.df)
    df = (
        results.map_column_values("dataset", dataset_map)
        .apply_to_column("dataset", decorate_dataset)
        .apply_to_column("true_cts", lambda ct: acc_from_ct(acc, ct), new_col="true_accs")
        .apply_to_column(["method", "true_accs", "estim_acc_ranges"], get_acc_coverage, new_col="coverage")
        .apply_to_column(["method", "estim_acc_ranges"], get_acc_amplitude, new_col="amplitude")
        .apply_to_column(["method", "true_accs", "estim_acc_ranges"], get_acc_winkler, new_col="winkler")
        .select_columns(["classifier", "dataset", "method", "acc_err", "true_accs", "coverage", "amplitude", "winkler"])
        .df
    )
    return df, dataset_order


def gen_tables(pargs):
    experiment = EXPERIMENT
    domain = pargs.domain
    metrics = _selected_metrics(pargs)

    main_base_dir = os.path.join(env.root_dir, "main")
    table_dir = _table_dir(pargs)
    tabular_dir = os.path.join(table_dir, "tabular")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(tabular_dir, exist_ok=True)

    # tbls = []
    document_tables = []
    accs = get_acc_names()
    for acc in accs:
        classifiers = _ordered_classifiers(main_base_dir, domain, acc)
        if not classifiers:
            continue

        name = f"{experiment}_{domain}_{acc}"
        include = _included(pargs)
        methods = _selected_methods(pargs)
        df, dataset_order = load_table_frame(main_base_dir, domain, acc, classifiers, include, methods=methods)

        # one table per metric (user's decision of 2026-11-27): main_<domain>_<acc>_<metric>.tex
        for metric in metrics:
            tbl = _results_latex_table(
                df, (metric,), pargs.show_std, dataset_order, include, methods=methods, groups=_selected_groups(pargs)
            )
            tabular_filename = f"{name}_{metric}.tex"
            with open(os.path.join(tabular_dir, tabular_filename), "w") as f:
                f.write(tbl)

            document_tables.append(
                (
                    f"tabular/{tabular_filename}",
                    f"{metrics_map[metric]} of {_escape_latex_text(acc)} results on {_escape_latex_text(domain)} "
                    "datasets: mean over the bags; in bold, the best and the methods not significantly different from "
                    f"it (Wilcoxon, $\\alpha={WILCOXON_ALPHA:g}$).",
                    f"tab:{experiment}-{domain}-{acc}-{metric}",
                )
            )
        print(f"tables {name}_<metric> genned")

    if not document_tables:
        raise RuntimeError(f"No tables generated for domain={domain!r}.")

    document_path = os.path.join(table_dir, f"{experiment}_{domain}.tex")
    with open(document_path, "w") as f:
        f.write(_results_latex_document(document_tables))


def gen_pdf(pargs):
    experiment = EXPERIMENT
    domain = pargs.domain
    table_dir = _table_dir(pargs)
    tex_filename = f"{experiment}_{domain}.tex"
    tex_path = os.path.join(table_dir, tex_filename)

    if not os.path.exists(tex_path):
        raise FileNotFoundError(f"{tex_path} does not exist. Generate tables first.")

    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_filename],
        cwd=table_dir,
        check=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-t", "--tables", action="store_true", help="Generate tables")
    parser.add_argument("-p", "--pdf", action="store_true", help="Generate PDF from tables")
    parser.add_argument("-a", "--all", action="store_true", help="Generate both tables and PDF")
    parser.add_argument("--text", action="store_const", dest="domain", const="text")
    parser.add_argument("--image", action="store_const", dest="domain", const="image")
    parser.add_argument("--classic", action="store_const", dest="domain", const="classic")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=None, help="Metrics to include in tables")
    parser.add_argument("--no-std", action="store_false", dest="show_std", help="Show only means, without std")
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        help=f"Methods to show next to those of the main tables: stored methods or the -tcal methods of E5.3 "
        f"({', '.join(TCAL_METHODS)}) (output under main/{EXTENDED_DIR}/)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help=f"Exactly these methods, in this order, in place of those of the main tables (exclusive with "
        f"--include; output under main/{METHODS_DIR}/); a pair without results of a method shows -",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Groups of methods, each a comma-separated list (e.g. SQS-H,SQS-H-KDEy PQ,PQ-KDEy): the columns are their "
        "methods in this order, and the bold and the dagger marks are computed within each group (exclusive with "
        f"--methods and --include; output under main/{METHODS_DIR}/)",
    )
    parser.add_argument(
        "--table-dir",
        "--output-dir",
        dest="table_dir",
        default=None,
        help="Directory where table documents and tabular fragments are saved",
    )
    pargs = parser.parse_args()

    if pargs.domain is None:
        raise ValueError("Please specify a domain.")

    if pargs.tables or pargs.all:
        gen_tables(pargs)
    if pargs.pdf or pargs.all:
        gen_pdf(pargs)
