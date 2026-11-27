import os
import subprocess
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from matplotlib.colors import rgb2hex

import uncawe.env as env
from uncawe.config import acc_from_ct, get_acc_names, get_method_names
from uncawe.experiments.methods import FIXED_C_VARIANTS, KDEY_HF_VARIANTS
from uncawe.main import EXPERIMENT
from uncawe.results import Results
from uncawe.tables import main as main_tables
from uncawe.tables.common import METHOD_LATEX_MACROS

METRICS = ("acc_err", "winkler")
LOWER_IS_BETTER = {"acc_err": True, "winkler": True}
# the rank tables rank the methods of the main tables (tables/main.py:MAIN_METHODS, since 2026-11-09) except those
# listed here; L-CBPE, which runs only on binary datasets, stays listed although the main tables no longer show it, and
# AC (E8.1 of docs/ext8_average_confidence.md, card WP-29), a baseline compared with L-CBPE in a table of its own, is
# listed with it (user's decision of 2026-11-20); L-CBPE-LSB (E8.3, card WP-32) as L-CBPE; AC-LSB, the default AC, is
# ranked since 2026-11-26 (user's decision), as a method of the main tables
RANK_ONLY_EXCLUDED = {"L-CBPE", "AC", "L-CBPE-LSB"}
RANK_ONLY_INCLUDED: set[str] = set()
EXCLUDED_METHODS = (RANK_ONLY_EXCLUDED | main_tables.EXCLUDED_METHODS) - RANK_ONLY_INCLUDED
BEST_RGB = (138, 154, 91)
# BEST_RGB = (172, 207, 173)
WHITE_RGB = (255, 255, 255)
WHITE_RANK = 6.0
VALUE_FORMAT = "{:.2f}"
VALUE_COLUMN_WIDTH = "1.30cm"
WILCOXON_ALPHA = 0.05
DAGGER_MARK = "$^{\\dag}$"
PHANTOM_DAGGER_MARK = "\\phantom{$^\\dag$}"


def _selected_metrics(pargs) -> tuple[str, ...]:
    if pargs.metrics is None:
        return METRICS

    unknown_metrics = [metric for metric in pargs.metrics if metric not in METRICS]
    if unknown_metrics:
        raise ValueError(f"Unknown metrics: {', '.join(unknown_metrics)}. Available metrics: {', '.join(METRICS)}.")

    return tuple(metric for metric in METRICS if metric in pargs.metrics)


def _methods(include: tuple[str, ...] = ()) -> list[str]:
    """The methods of the rank tables: those of ``main`` without ``EXCLUDED_METHODS``, plus the excluded ones named in
    ``include`` (e.g. the eight methods of E3.1, ``--include-e31``, and the two of E3.2, ``--include-e32``)."""
    names = main_tables.ordered_method_names()
    return [
        method
        for method in names
        if (method in get_method_names() and method not in EXCLUDED_METHODS) or method in include
    ]


# output subfolder of the rank tables with included methods, so that the tables of the paper are not overwritten
EXTENDED_DIR = "extended"


def _rgb_array(rgb: tuple[int, int, int]) -> np.ndarray:
    return np.array(rgb).astype(float) / 255.0


def _rank_color(value: float) -> str:
    if pd.isna(value):
        return ""

    alpha = float(np.clip((value - 1.0) / (WHITE_RANK - 1.0), 0.0, 1.0))
    rgb = _rgb_array(BEST_RGB) * (1.0 - alpha) + _rgb_array(WHITE_RGB) * alpha
    return rgb2hex(rgb)


def _format_rank_table(mean_rank: pd.DataFrame) -> pd.DataFrame:
    formatted = pd.DataFrame("", index=mean_rank.index, columns=mean_rank.columns)
    for col in mean_rank.columns:
        formatted[col] = ["-" if pd.isna(value) else VALUE_FORMAT.format(value) for value in mean_rank[col]]
    return formatted


def _latex_column_format(methods: list[str], metrics: tuple[str, ...]) -> str:
    value_column = f"w{{c}}{{{VALUE_COLUMN_WIDTH}}}"
    baseline_count = main_tables._baseline_count(methods)
    groups = [f"*{{{count}}}{{{value_column}}}" for count in (baseline_count, len(methods) - baseline_count) if count]
    return "l" + "|".join("|".join(groups) for _ in metrics)


def _apply_significance_markers(table: pd.DataFrame, markers: pd.DataFrame) -> pd.DataFrame:
    marked = table.copy()
    for col in marked.columns:
        marked[col] = [
            _format_significance_marker(value, bool(marker)) for value, marker in zip(marked[col], markers[col])
        ]
    return marked


def _format_significance_marker(value: str, marker: bool) -> str:
    if not value or value == "-":
        return value
    return f"{value}{DAGGER_MARK if marker else PHANTOM_DAGGER_MARK}"


def _rank_cell_styles(mean_rank: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    styles = pd.DataFrame("", index=mean_rank.index, columns=mean_rank.columns)

    for metric in metrics:
        metric_values = mean_rank.xs(metric, axis=1, level="metric")

        for classifier, values in metric_values.iterrows():
            for method, color in values.apply(_rank_color).items():
                if color:
                    styles.loc[classifier, (method, metric)] = (
                        f"background-color: {color}; color: {main_tables._text_color(color)};"
                    )

            best_value = values.min(skipna=True)
            if pd.isna(best_value):
                continue
            best_mask = np.isclose(values, best_value)
            for method in values.index[best_mask]:
                styles.loc[classifier, (method, metric)] += " font-weight: bold;"

    return styles


def _mean_sample_values(df: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    return (
        df.groupby(["classifier", "dataset", "method"], sort=False, observed=True)[list(metrics)].mean().reset_index()
    )


def _dataset_rank_values(df: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    mean_values = _mean_sample_values(df, metrics)
    long = mean_values.melt(
        id_vars=["classifier", "dataset", "method"],
        value_vars=list(metrics),
        var_name="metric",
        value_name="value",
    )
    long["rank"] = np.nan

    for metric in metrics:
        mask = long["metric"] == metric
        long.loc[mask, "rank"] = (
            long.loc[mask]
            .groupby(["classifier", "dataset", "metric"], sort=False, observed=True)["value"]
            .rank(method="average", ascending=LOWER_IS_BETTER[metric])
        )

    return long


def _rank_mean_values(dataset_ranks: pd.DataFrame) -> pd.DataFrame:
    return (
        dataset_ranks.groupby(["classifier", "method", "metric"], sort=False, observed=True)["rank"]
        .mean()
        .unstack(["method", "metric"])
    )


def _significance_markers(
    dataset_ranks: pd.DataFrame,
    mean_rank: pd.DataFrame,
    methods: list[str],
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    markers = pd.DataFrame(False, index=mean_rank.index, columns=mean_rank.columns)

    for classifier, group in dataset_ranks.groupby("classifier", sort=False, observed=True):
        if classifier not in mean_rank.index:
            continue

        for metric in metrics:
            if metric not in mean_rank.columns.get_level_values("metric"):
                continue

            values = mean_rank.xs(metric, axis=1, level="metric").loc[classifier]
            best_method = _best_rank_method(values, methods)
            if best_method is None:
                continue

            metric_ranks = group.loc[group["metric"] == metric, :]
            ranks = metric_ranks.pivot(index="dataset", columns="method", values="rank")
            if best_method not in ranks:
                continue

            best_ranks = pd.to_numeric(ranks[best_method], errors="coerce")
            for method in methods:
                if method == best_method or method not in ranks:
                    continue

                method_ranks = pd.to_numeric(ranks[method], errors="coerce")
                paired = pd.concat([best_ranks, method_ranks], axis=1).dropna()
                if paired.empty:
                    continue

                if _wilcoxon_not_significantly_different(paired.iloc[:, 0], paired.iloc[:, 1]):
                    markers.loc[classifier, (method, metric)] = True

    return markers


def _best_rank_method(values: pd.Series, methods: list[str]) -> str | None:
    values = values.dropna()
    if values.empty:
        return None

    best_value = values.min()
    best_methods = [method for method in methods if method in values.index and np.isclose(values[method], best_value)]
    return best_methods[0] if best_methods else None


def _wilcoxon_not_significantly_different(best_ranks: pd.Series, method_ranks: pd.Series) -> bool:
    differences = np.asarray(best_ranks, dtype=float) - np.asarray(method_ranks, dtype=float)
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return False
    if np.allclose(differences, 0):
        return True

    try:
        pvalue = main_tables.wilcoxon(differences, alternative="two-sided").pvalue
    except ValueError:
        return False

    return bool(np.isfinite(pvalue) and pvalue >= WILCOXON_ALPHA)


def _rank_parts(df: pd.DataFrame, metrics: tuple[str, ...], methods: list[str] | None):
    """The methods shown, and the formatted cells (with the $^\\dagger$ marks) and the styles of the mean ranks, with
    (method, metric) columns and one row per classifier."""
    dataset_ranks = _dataset_rank_values(df, metrics)
    mean_rank = _rank_mean_values(dataset_ranks)
    ranked = mean_rank.columns.get_level_values("method")
    methods = [method for method in (_methods() if methods is None else methods) if method in ranked]
    missing = sorted(set(ranked) - set(methods))
    if missing:
        raise ValueError(f"Ranked methods without a column: {', '.join(missing)}")
    columns = main_tables._ordered_columns(methods, metrics)
    rows = pd.Index(
        [classifier for classifier in main_tables.CLASSIFIER_FILTER if classifier in mean_rank.index],
        name="classifier",
    )
    rows = rows.append(pd.Index([classifier for classifier in mean_rank.index if classifier not in rows]))

    mean_rank = mean_rank.reindex(index=rows, columns=columns)
    table = _format_rank_table(mean_rank)
    significance_markers = _significance_markers(dataset_ranks, mean_rank, methods, metrics)
    table = _apply_significance_markers(table, significance_markers)
    styles = _rank_cell_styles(mean_rank, metrics)
    return methods, table, styles


def _rank_latex_table(df: pd.DataFrame, metrics: tuple[str, ...] = METRICS, methods: list[str] | None = None) -> str:
    """The rank table of ``df`` with the metrics side by side; ``methods`` gives the columns and their order (default
    ``_methods()``), and must include every method of ``df``, since all of them are ranked."""
    methods, table, styles = _rank_parts(df, metrics, methods)
    table = main_tables._to_display_column_order(table, methods, metrics)
    styles = main_tables._to_display_column_order(styles, methods, metrics)
    latex_columns = main_tables._latex_display_columns(table.columns)
    table.columns = latex_columns
    styles.columns = latex_columns

    latex = table.style.apply(lambda _: styles, axis=None).to_latex(
        column_format=_latex_column_format(methods, metrics),
        hrules=True,
        clines="skip-last;data",
        multicol_align="c|",
        convert_css=True,
    )
    # one metric per table since 2026-11-24 (user's decision): its name heads the columns, above the method families
    return _hide_latex_header_names(latex, methods, metrics, show_metric_names=True)


def _stacked_rank_latex_table(
    df: pd.DataFrame, metrics: tuple[str, ...] = METRICS, methods: list[str] | None = None
) -> str:
    """The rank table of ``df`` with the metrics stacked (user's decision of 2026-11-28): one block of rows per metric
    (AE above, the Winkler score below), each with one row per classifier, and the method columns once; the first
    column holds the metric name, rotated counter-clockwise over the rows of its block. Ranks, colours, bold and
    $^\\dagger$ marks are computed per metric, as in :func:`_rank_latex_table`."""
    methods, table, styles = _rank_parts(df, metrics, methods)
    tables, style_blocks = [], []
    for metric in metrics:
        label = f"\\rotatebox[origin=c]{{90}}{{{main_tables.metrics_map[metric]}}}"
        block = table.xs(metric, axis=1, level="metric").reindex(columns=methods)
        block_styles = styles.xs(metric, axis=1, level="metric").reindex(columns=methods)
        index = pd.MultiIndex.from_product([[label], block.index], names=[None, None])
        block.index = index
        block_styles.index = index
        tables.append(block)
        style_blocks.append(block_styles)
    stacked = pd.concat(tables)
    stacked_styles = pd.concat(style_blocks)
    labels = [main_tables._escape_latex_text(main_tables.METHOD_LATEX_LABELS.get(m, m)) for m in methods]
    stacked.columns = labels
    stacked_styles.columns = labels

    latex = stacked.style.apply(lambda _: stacked_styles, axis=None).to_latex(
        column_format="l" + _latex_column_format(methods, (metrics[0],)),
        hrules=True,
        clines="skip-last;data",
        multirow_align="c",
        convert_css=True,
    )
    lines = latex.splitlines()
    head = lines.index("\\toprule")
    n_columns = 2 + len(methods)
    header = [
        main_tables._method_family_header_line(2, methods, (metrics[0],)),
        f"\\cmidrule(l){{3-{n_columns}}}",
        main_tables._protect_numeric_header_cells(lines[head + 1], 2, methods, (metrics[0],)),
    ]
    lines = lines[: head + 1] + header + lines[head + 2 :]
    # no rule before the bottom rule; the rule between the blocks of two metrics spans the whole table
    lines = main_tables._drop_cmidrule_before_bottomrule(lines)
    lines = ["\\midrule" if line.startswith("\\cline{1-") else line for line in lines]
    return "\n".join(lines) + "\n"


def _metric_cmidrules(n_methods: int, n_metrics: int) -> str:
    """One ``\\cmidrule`` under each metric of the header, over its ``n_methods`` columns."""
    rules = []
    for idx in range(n_metrics):
        first = 2 + idx * n_methods
        trim = "r" if idx < n_metrics - 1 else "l"
        rules.append(f"\\cmidrule({trim}){{{first}-{first + n_methods - 1}}}")
    return "".join(rules)


def _hide_latex_header_names(
    latex: str,
    methods: list[str],
    metrics: tuple[str, ...],
    show_metric_names: bool = True,
) -> str:
    lines = latex.splitlines()
    formatted = []
    skip_classifier_header = False

    for line in lines:
        if line.startswith("metric & "):
            if show_metric_names:
                formatted.append(
                    main_tables._format_metric_header_separators(line.replace("metric & ", " & ", 1), len(metrics))
                )
                formatted.append(_metric_cmidrules(len(methods), len(metrics)))
                formatted.append(main_tables._method_family_header_line(1, methods, metrics))
                formatted.append(_metric_cmidrules(len(methods), len(metrics)))
            skip_classifier_header = False
        elif line.startswith("method & "):
            formatted.append(_protect_method_header_cells(line.replace("method & ", " & ", 1), 1, methods, metrics))
            skip_classifier_header = True
        elif skip_classifier_header and line.startswith("classifier & "):
            skip_classifier_header = False
        else:
            formatted.append(line)
            skip_classifier_header = False

    return "\n".join(formatted) + "\n"


def _protect_method_header_cells(
    line: str,
    index_columns: int,
    methods: list[str],
    metrics: tuple[str, ...],
) -> str:
    if " \\\\" not in line:
        return line

    body, suffix = line.rsplit(" \\\\", 1)
    cells = body.split(" & ")
    for idx in range(index_columns, len(cells)):
        cell = cells[idx].strip()
        if cell and not cell.startswith("\\multicolumn"):
            cell = f"\\rotatebox{{90}}{{{cell}}}"
            align = main_tables._method_header_align(
                idx - index_columns, methods, metrics, main_tables._baseline_count(methods)
            )
            cells[idx] = f"\\multicolumn{{1}}{{{align}}}{{{cell}}}"
    return " & ".join(cells) + " \\\\" + suffix


def _prepare_results(acc_name: str, domain: str, methods: list[str]) -> pd.DataFrame:
    main_base_dir = os.path.join(env.root_dir, "main")
    classifiers = main_tables._ordered_classifiers(main_base_dir, domain, acc_name)
    if not classifiers:
        return pd.DataFrame()

    results = main_tables.load_results(main_base_dir, acc_name, domain, classifiers, methods)
    results = Results(main_tables.drop_methods_without_estimates(results.df))
    return (
        results.apply_to_column("true_cts", lambda ct: acc_from_ct(acc_name, ct), new_col="true_accs")
        .apply_to_column(["method", "true_accs", "estim_acc_ranges"], main_tables.get_acc_winkler, new_col="winkler")
        .select_columns(["classifier", "dataset", "method", "acc_err", "true_accs", "winkler"])
        .df
    )


def _table_dir(pargs) -> str:
    if pargs.table_dir is not None:
        return pargs.table_dir
    base = os.path.join(env.root_dir, "tables", "rank")
    return os.path.join(base, EXTENDED_DIR) if _included(pargs) else base


def _included(pargs) -> tuple[str, ...]:
    include = tuple(getattr(pargs, "include", None) or ())
    if getattr(pargs, "include_e31", False):
        include += tuple(FIXED_C_VARIANTS)
    if getattr(pargs, "include_e32", False):
        include += tuple(method for method in KDEY_HF_VARIANTS if method not in include)
    unknown = [method for method in include if method not in main_tables.ordered_method_names()]
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(unknown)}")
    return include


def _rank_latex_document(tables: list[tuple[str, str, str]]) -> str:
    lines = [
        "\\documentclass{article}",
        "\\usepackage[table]{xcolor}",
        "\\usepackage{adjustbox}",
        "\\usepackage{array}",
        "\\usepackage{booktabs}",
        "\\usepackage{geometry}",
        "\\usepackage{graphicx}",
        "\\usepackage{multirow}",
        "\\geometry{margin=1in}",
        f"\\setlength{{\\tabcolsep}}{{{main_tables.TABLE_COLUMN_SEP}}}",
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
                "\\begin{adjustbox}{max width=0.8\\textwidth}",
                f"\\input{{{input_path}}}",
                "\\end{adjustbox}",
                "\\end{table}",
                "",
            ]
        )

    lines.append("\\end{document}")
    return "\n".join(lines) + "\n"


def gen_tables(pargs):
    domain = pargs.domain
    metrics = _selected_metrics(pargs)
    methods = _methods(_included(pargs))

    table_dir = _table_dir(pargs)
    tabular_dir = os.path.join(table_dir, "tabular")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(tabular_dir, exist_ok=True)

    document_tables = []
    for acc_name in get_acc_names():
        try:
            df = _prepare_results(acc_name, domain, methods)
        except ValueError:
            continue
        if df.empty:
            continue

        # one table per accuracy measure with the metrics stacked, AE above and the Winkler score below (user's
        # decision of 2026-11-28; one table per metric from 2026-11-24, the metrics side by side before)
        name = f"{EXPERIMENT}_{domain}_{acc_name}_rank"
        table = _stacked_rank_latex_table(df, metrics, methods)
        tabular_filename = f"{name}.tex"
        with open(os.path.join(tabular_dir, tabular_filename), "w") as f:
            f.write(table)

        metric_names = " and ".join(main_tables.metrics_map[metric] for metric in metrics)
        document_tables.append(
            (
                f"tabular/{tabular_filename}",
                (
                    f"Mean rank by {metric_names} of {_escape_latex_text(acc_name)} results on "
                    f"{_escape_latex_text(domain)} datasets."
                ),
                f"tab:{EXPERIMENT}-{domain}-{acc_name}-rank",
            )
        )
        print(f"table {name} genned")

    if not document_tables:
        raise RuntimeError(f"No rank tables generated for domain={domain!r}.")

    document_path = os.path.join(table_dir, f"{EXPERIMENT}_{domain}_rank.tex")
    with open(document_path, "w") as f:
        f.write(_rank_latex_document(document_tables))


def _escape_latex_text(text: str) -> str:
    return main_tables._escape_latex_text(text)


def gen_pdf(pargs):
    domain = pargs.domain
    table_dir = _table_dir(pargs)
    tex_filename = f"{EXPERIMENT}_{domain}_rank.tex"
    tex_path = os.path.join(table_dir, tex_filename)

    if not os.path.exists(tex_path):
        raise FileNotFoundError(f"{tex_path} does not exist. Generate rank tables first.")

    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_filename],
        cwd=table_dir,
        check=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate LaTeX mean-rank tables for the main experiment.")
    parser.add_argument("-t", "--tables", action="store_true", help="Generate tables")
    parser.add_argument("-p", "--pdf", action="store_true", help="Generate PDF from rank tables")
    parser.add_argument("-a", "--all", action="store_true", help="Generate both tables and PDF")
    parser.add_argument("--text", action="store_const", dest="domain", const="text")
    parser.add_argument("--image", action="store_const", dest="domain", const="image")
    parser.add_argument("--classic", action="store_const", dest="domain", const="classic")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=None, help="Metrics to include in tables")
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        help=f"Methods excluded from the tables of main to rank too (output under rank/{EXTENDED_DIR}/)",
    )
    parser.add_argument(
        "--include-e31",
        action="store_true",
        help=f"Rank the eight methods of E3.1 too (output under rank/{EXTENDED_DIR}/)",
    )
    parser.add_argument(
        "--include-e32",
        action="store_true",
        help=f"Rank the two methods of E3.2 too (output under rank/{EXTENDED_DIR}/)",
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
