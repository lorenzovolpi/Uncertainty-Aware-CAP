r"""The SQS methods with PACC and with KDEy as quantifier, side by side (card WP-36; paper table since 2026-11-29, user's
decision, ``docs/paper.md``).

Columns: AE and the Winkler score $\mathcal W$ at $\alpha=0.05$ side by side, each with the pairs of ``PAIRS`` in the
order of the main table: SQS-H, SQS-H$_\text{bs}$ and SQS-S, each with PACC (``SQS-H``, ``SQS-Hbs``, ``PQ``, the default
versions until 2026-11-28) and with KDEy (``SQS-H-KDEy``, ``SQS-Hbs-KDEy``, ``PQ-KDEy``, the default versions since
2026-11-29). As an ablation table, both versions name their quantifier (``LABELS``: SQS-H-PACC, SQS-H-KDEy,
SQS-H$_\text{bs}$-PACC, SQS-H$_\text{bs}$-KDEy, SQS-S-PACC, SQS-S-KDEy; user's decisions of 2026-11-29), also now
that the KDEy versions have the plain labels in the other tables. Rows:
classifier and dataset of ``main``; cells: the mean over the bags (and, without ``--no-std``, the standard deviation).

Everything is decided within each pair (user's decisions of 2026-11-29): in full green (``main.MAIN_BEST_RGB``) the
better mean, the partner white; a $^\dagger$ (``main.DAGGER_MARK``) on both when the two-sided Wilcoxon signed-rank
test of the paired per-bag scores at ``main.WILCOXON_ALPHA`` finds no significant difference (third decision of
2026-11-29; before, on the partner only); no bold (until
the second decision of 2026-11-29, the better mean and a tied partner in bold). Under the results, the numbers of rows
where each method wins, ties and loses against its partner (same test) and the average rank over the six methods (not
in bold), the better of each pair in full green, per metric (user's decision of 2026-11-29; first, the best of the
six). A vertical line after each pair (user's decision of 2026-11-29). No row of "Our methods" over the columns (user's decision of 2026-11-29). Every method targets the realised table of the bag and is scored against it (``true_cts``).

Output: ``<OUT_DIR>/uncawe/tables/sqs_kdey/`` (``tabular/sqs_kdey_classic_<acc>.tex``, one per accuracy measure, and
the document ``sqs_kdey_classic.tex``). ``make run-tables-sqs-kdey ARGS="--tables --no-std"`` (the paper version) or
``make run-paper-table-sqs-kdey``. Before 2026-11-29 the comparison was made with ``tables/main.py --groups`` under
``tables/main/sqs_kdey/`` (one table per metric, colours over the row).
"""

import os
import subprocess
from argparse import ArgumentParser

from uncawe import env
from uncawe.config import get_acc_names
from uncawe.main import EXPERIMENT
from uncawe.tables import main as main_tables

TABLE_NAME = "sqs_kdey"
# (PACC version, KDEy version), in the order of the main table
PAIRS = (("SQS-H", "SQS-H-KDEy"), ("SQS-Hbs", "SQS-Hbs-KDEy"), ("PQ", "PQ-KDEy"))
METHODS = tuple(method for pair in PAIRS for method in pair)
# both versions with their quantifier, an ablation table (user's decision of 2026-11-29), unlike tables/common.py, where
# the KDEy versions (the defaults) have the plain labels
LABELS = {
    "SQS-H": "\\sqsh{}-PACC",
    "SQS-H-KDEy": "\\sqsh{}-KDEy",
    "SQS-Hbs": "\\sqshbs{}-PACC",
    "SQS-Hbs-KDEy": "\\sqshbs{}-KDEy",
    "PQ": "\\pq{}-PACC",
    "PQ-KDEy": "\\pq{}-KDEy",
}


def table_dir(path: str | None = None) -> str:
    return path if path is not None else os.path.join(env.root_dir, "tables", TABLE_NAME)


def tabular_name(domain: str, acc: str) -> str:
    return f"{TABLE_NAME}_{domain}_{acc}"


def results_latex(df, metrics=main_tables.METRICS, show_std: bool = True, dataset_order=None) -> str:
    """The LaTeX tabular of ``df`` (per-bag scores of ``main_tables.load_table_frame``) with colours and daggers per pair."""
    return main_tables._results_latex_table(
        df,
        tuple(metrics),
        show_std,
        dataset_order,
        methods=list(METHODS),
        groups=[list(pair) for pair in PAIRS],
        group_colors=True,
        labels=LABELS,
        family_header=False,
        tied_mark="dagger",
        group_lines=True,
        color_best_rank=True,
    )


def _caption(acc: str, domain: str) -> str:
    return (
        f"SQS methods with PACC and with KDEy as quantifier ({main_tables._escape_latex_text(acc)}, "
        f"{main_tables._escape_latex_text(domain)} datasets): mean over the bags. Within each pair, in green the better "
        "mean; $^{\\dag}$: the two not significantly different "
        f"(Wilcoxon, $\\alpha={main_tables.WILCOXON_ALPHA:g}$)."
    )


def gen_tables(pargs):
    domain = pargs.domain
    main_base_dir = os.path.join(env.root_dir, EXPERIMENT)
    out = table_dir(pargs.table_dir)
    tabular_dir = os.path.join(out, "tabular")
    os.makedirs(tabular_dir, exist_ok=True)

    document_tables = []
    for acc in get_acc_names():
        classifiers = main_tables._ordered_classifiers(main_base_dir, domain, acc)
        if not classifiers:
            continue
        df, dataset_order = main_tables.load_table_frame(main_base_dir, domain, acc, classifiers, methods=list(METHODS))
        if df.empty:
            continue
        name = tabular_name(domain, acc)
        with open(os.path.join(tabular_dir, f"{name}.tex"), "w") as f:
            f.write(results_latex(df, main_tables._selected_metrics(pargs), pargs.show_std, dataset_order))
        document_tables.append((f"tabular/{name}.tex", _caption(acc, domain), f"tab:{name}"))
        print(f"table {name} genned")

    if not document_tables:
        raise RuntimeError(f"No tables generated for domain={domain!r}.")
    with open(os.path.join(out, f"{TABLE_NAME}_{domain}.tex"), "w") as f:
        f.write(main_tables._results_latex_document(document_tables))


def gen_pdf(pargs):
    out = table_dir(pargs.table_dir)
    tex_filename = f"{TABLE_NAME}_{pargs.domain}.tex"
    if not os.path.exists(os.path.join(out, tex_filename)):
        raise FileNotFoundError(f"{os.path.join(out, tex_filename)} does not exist. Generate tables first.")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_filename], cwd=out, check=True)


def parse_args():
    parser = ArgumentParser(description="The SQS methods with PACC and with KDEy, side by side.")
    parser.add_argument("-t", "--tables", action="store_true", help="Generate tables")
    parser.add_argument("-p", "--pdf", action="store_true", help="Generate PDF from tables")
    parser.add_argument("-a", "--all", action="store_true", help="Generate both tables and PDF")
    parser.add_argument("--classic", action="store_const", dest="domain", const="classic")
    parser.add_argument("--metrics", nargs="+", choices=main_tables.METRICS, default=None)
    parser.add_argument("--no-std", action="store_false", dest="show_std", help="Show only means, without std")
    parser.add_argument("--table-dir", default=None, help="Directory of the table document and tabular fragments")
    pargs = parser.parse_args()
    if pargs.domain is None:
        raise ValueError("Please specify a domain.")
    return pargs


def main():
    pargs = parse_args()
    if pargs.tables or pargs.all:
        gen_tables(pargs)
    if pargs.pdf or pargs.all:
        gen_pdf(pargs)


if __name__ == "__main__":
    main()
