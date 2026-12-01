import os
import re
import unittest

import numpy as np
import pandas as pd

from uncawe.tables import main as main_tables
from uncawe.tables.common import METHOD_LATEX_LABELS, METHOD_LATEX_PREAMBLE

METHODS = list(main_tables.MAIN_METHODS)
METRICS = ("acc_err", "winkler")
N = len(METHODS)
# the baselines: DoC, QuAcc, LEAP and, since 2026-11-26, AC-LSB (the default AC)
B = 4
OURS = N - B
NUMERIC = "c"


class TestMainTableHeader(unittest.TestCase):
    def test_baselines_are_doc_quacc_leap_ac(self):
        self.assertEqual(main_tables._baseline_count(METHODS), B)
        self.assertEqual(METHODS[:B], ["DoC", "QuAcc_NxN", "O-LEAP", "AC-LSB"])

    def test_column_format_has_a_line_after_leap_and_between_metrics(self):
        group = NUMERIC * B + "|" + NUMERIC * OURS
        self.assertEqual(main_tables._latex_column_format(METHODS, METRICS, 2), "ll" + group + "|" + group)

    def test_family_header_spans_baselines_and_other_methods(self):
        line = main_tables._method_family_header_line(2, METHODS, METRICS)
        self.assertEqual(
            line,
            f" &  & \\multicolumn{{{B}}}{{c|}}{{Baseline methods}} & \\multicolumn{{{OURS}}}{{c|}}{{Our methods}}"
            f" & \\multicolumn{{{B}}}{{c|}}{{Baseline methods}} & \\multicolumn{{{OURS}}}{{c}}{{Our methods}} \\\\",
        )

    def test_rules_span_the_methods_of_each_metric(self):
        self.assertEqual(main_tables._metric_cmidrules(2, 10, 2), "\\cmidrule(r){3-12}\\cmidrule(l){13-22}")

    def test_method_header_has_a_line_after_leap(self):
        aligns = [main_tables._method_header_align(i, METHODS, METRICS, 3) for i in range(2 * N)]
        self.assertEqual(aligns[2], "c|")
        self.assertEqual(aligns[N - 1], "c|")
        self.assertEqual(aligns[N + 2], "c|")
        self.assertEqual(aligns[2 * N - 1], "c")
        self.assertEqual(aligns.count("c|"), 3)


class TestMethodLatexMacros(unittest.TestCase):
    def test_every_label_macro_is_defined(self):
        used = {m for label in METHOD_LATEX_LABELS.values() for m in re.findall(r"\\[a-z]+", label)}
        defined = set(re.findall(r"\\newcommand\{(\\[a-z]+)\}", METHOD_LATEX_PREAMBLE))
        self.assertLessEqual(used, defined)

    def test_main_document_defines_the_macros(self):
        self.assertIn(METHOD_LATEX_PREAMBLE, main_tables._results_latex_document([]))

    def test_main_document_box_limits_width_and_height(self):
        document = main_tables._results_latex_document([("tabular/t.tex", "caption", "tab:t")])
        self.assertIn("\\begin{adjustbox}{max width=0.8\\textwidth, max totalheight=0.85\\textheight}", document)

    def test_plain_centred_columns_without_siunitx(self):
        document = main_tables._results_latex_document([("tabular/t.tex", "caption", "tab:t")])
        self.assertNotIn("siunitx", document)
        self.assertNotIn("\\sisetup", document)
        self.assertEqual(main_tables.NUMERIC_COLUMN, "c")
        # the unmarked cells as wide as the marked ones, so that the centred numbers stay aligned
        marked = main_tables._apply_dagger_marks(
            pd.DataFrame({"a": ["0.100", "0.200", main_tables.EMPTY_CELL]}), pd.DataFrame({"a": [True, False, True]})
        )
        self.assertEqual(
            list(marked["a"]),
            ["0.100$^{\\dag}$", "0.200\\phantom{$^\\dag$}", main_tables.EMPTY_CELL],
        )
        # the standard deviation after a $\pm$ in math mode (siunitx no longer parses it)
        mean = pd.DataFrame({"a": [0.1]})
        self.assertEqual(main_tables._format_mean_std(mean, mean, True)["a"][0], "0.100 $\\pm$ 0.100")


if __name__ == "__main__":
    unittest.main()


def _bags(scores: dict[str, list[float]], dataset: str = "d1", classifier: str = "LR") -> pd.DataFrame:
    """Per-bag rows of one table row: the same scores for AE and the Winkler score."""
    return pd.DataFrame(
        [
            {"classifier": classifier, "dataset": dataset, "method": m, "acc_err": v, "winkler": v}
            for m, values in scores.items()
            for v in values
        ]
    )


def _mean(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.groupby(["classifier", "dataset", "method"], sort=False)[list(METRICS)].mean().unstack("method")
    mean = mean.swaplevel(0, 1, axis=1)
    mean.columns = mean.columns.set_names(["method", "metric"])
    return mean


class TestBoldAndColours(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        base = rng.random(40)
        # A best; B the same as A up to tiny noise (tied); C clearly worse
        self.scores = {
            "SQS-H": list(base + 0.1),
            "PQ": list(base + 0.1 + rng.normal(0, 1e-3, 40)),
            "DoC": list(base + 2.0),
        }
        self.df = _bags(self.scores, "d1")

    def test_bold_is_the_best_and_the_tied_methods_without_daggers(self):
        methods = list(self.scores)
        latex = main_tables._results_latex_table(self.df, ("acc_err",), False, ["d1"], methods=methods)
        self.assertNotIn("\\dag", latex)
        # the cells of the row, in the order of ``methods``: SQS-H (best) and PQ (tied) in bold, DoC not
        row = next(line for line in latex.splitlines() if "d1" in line)
        cells = row.removesuffix(" \\\\").split(" & ")[-len(methods) :]
        self.assertEqual(["\\bfseries" in c for c in cells], [True, True, False])

    def test_green_to_white(self):
        green = "#" + "".join(f"{c:02x}" for c in main_tables.MAIN_BEST_RGB)
        colors = main_tables._best_to_sigma_gradient_colors(pd.Series([0.1, 0.15, 0.2, 0.5]), "acc_err", sigma=0.1)
        self.assertEqual(colors.iloc[0], green)
        self.assertEqual(colors.iloc[2], "#ffffff")
        self.assertEqual(colors.iloc[3], "#ffffff")
        # halfway: halfway between the green and white, never red
        middle = [int(colors.iloc[1][i : i + 2], 16) for i in (1, 3, 5)]
        expected = [round((255 + c) / 2) for c in main_tables.MAIN_BEST_RGB]
        self.assertTrue(all(abs(a - b) <= 1 for a, b in zip(middle, expected)))

    def test_single_metric_table_shows_the_metric_name(self):
        latex = main_tables._results_latex_table(self.df, ("winkler",), False, ["d1"], methods=list(self.scores))
        self.assertIn(main_tables.metrics_map["winkler"], latex)
        self.assertNotIn(main_tables.metrics_map["acc_err"], latex)


class TestSummaryRows(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        base = rng.random(30)
        # against the reference: A is clearly better, B clearly worse, C the same up to noise
        self.scores = {
            main_tables.WTL_REFERENCE: list(base + 1.0),
            "A": list(base + 0.2),
            "B": list(base + 3.0),
            "C": list(base + 1.0 + rng.normal(0, 1e-3, 30)),
        }
        self.methods = list(self.scores)

    def test_win_tie_loss(self):
        df = pd.concat([_bags(self.scores, "d1"), _bags(self.scores, "d2")])
        wtl = main_tables.win_tie_loss(df, ["classifier", "dataset"], _mean(df), self.methods, METRICS)
        for metric in METRICS:
            self.assertEqual(wtl[("A", metric)], (2, 0, 0))
            self.assertEqual(wtl[("B", metric)], (0, 0, 2))
            self.assertEqual(wtl[("C", metric)], (0, 2, 0))
            self.assertNotIn((main_tables.WTL_REFERENCE, metric), wtl)

    def test_reference_is_ac(self):
        self.assertEqual(main_tables.WTL_REFERENCE, "AC-LSB")
        self.assertEqual(main_tables.METHOD_LATEX_LABELS[main_tables.WTL_REFERENCE], "AC")

    def test_no_win_tie_loss_rows_without_the_reference(self):
        # AC-LSB has no macro-F1 or macro-K: those tables keep only the average rank
        methods = [m for m in METHODS if m != main_tables.WTL_REFERENCE]
        rng = np.random.default_rng(2)
        df = pd.concat([_bags({m: list(rng.random(20)) for m in methods}, d) for d in ("d1", "d2")])
        latex = main_tables._results_latex_table(df, METRICS, show_std=False, dataset_order=["d1", "d2"])
        tail = latex[latex.index("\\midrule", latex.index("d2")) :]
        lines = [line for line in tail.splitlines() if line.startswith("\\multicolumn{2}{l}")]
        self.assertEqual(len(lines), 1)
        self.assertIn("Avg.", lines[0])

    def test_average_ranks(self):
        df = pd.concat([_bags(self.scores, "d1"), _bags({**self.scores, "A": self.scores["B"]}, "d2")])
        ranks = main_tables.average_ranks(_mean(df), self.methods, METRICS)
        # d1: A 1, C and the reference about 2-3, B 4; d2: A and B tie for last (3.5)
        self.assertAlmostEqual(ranks[("A", "acc_err")], (1 + 3.5) / 2)
        self.assertAlmostEqual(ranks[("B", "winkler")], (4 + 3.5) / 2)

    def test_summary_rows_in_the_table(self):
        methods = [m for m in METHODS]
        rng = np.random.default_rng(1)
        df = pd.concat([_bags({m: list(rng.random(20)) for m in methods}, d) for d in ("d1", "d2")])
        latex = main_tables._results_latex_table(df, METRICS, show_std=False, dataset_order=["d1", "d2"])
        tail = latex[latex.index("\\midrule", latex.index("d2")) :]
        lines = [line for line in tail.splitlines() if line.startswith("\\multicolumn{2}{l}")]
        self.assertEqual(len(lines), 4)
        wins, ties, losses, ranks = lines
        for line, outcome in ((wins, "Wins"), (ties, "Ties"), (losses, "Losses")):
            self.assertIn(f"{{{outcome} vs AC}}", line)
        # one cell per method and metric after the label; the reference gets none
        rows = [line.removesuffix(" \\\\").split(" & ")[1:] for line in (wins, ties, losses)]
        reference = methods.index(main_tables.WTL_REFERENCE)
        for cells in rows:
            self.assertEqual(len(cells), 2 * N)
            self.assertEqual(cells[reference], "--")
            self.assertEqual(cells[N + reference], "--")
        # on each of the two rows of the table a method wins, ties or loses
        for column in range(2 * N):
            if column % N != reference:
                self.assertEqual(sum(int(cells[column].strip("{}")) for cells in rows), 2)
        self.assertIn("Avg.\\ rank", ranks)
        # the best average rank of each metric is in bold (ties all in bold)
        cells = ranks.removesuffix(" \\\\").split(" & ")[1:]
        for metric_cells in (cells[:N], cells[N:]):
            values = [float(c.strip("{}").replace("\\bfseries ", "")) for c in metric_cells]
            bold = [float(c.strip("{}").replace("\\bfseries ", "")) for c in metric_cells if "\\bfseries" in c]
            self.assertTrue(bold)
            self.assertTrue(all(np.isclose(v, min(values)) for v in bold))
        self.assertTrue(latex.rstrip().endswith("\\bottomrule\n\\end{tabular}"))


class TestSelectedMethods(unittest.TestCase):
    # --methods (user's request of 2026-11-27): exactly the given methods, in their order; a missing pair shows -
    SQS = ["SQS-H", "SQS-H-KDEy", "PQ", "PQ-KDEy", "SQS-Hbs", "SQS-Hbs-KDEy"]

    def test_exact_methods_in_order_with_missing_pairs(self):
        rng = np.random.default_rng(3)
        d1 = _bags({m: list(rng.random(10)) for m in self.SQS}, "d1")
        d2 = _bags({m: list(rng.random(10)) for m in self.SQS if m != "SQS-Hbs-KDEy"}, "d2")
        df = pd.concat([d1, d2, _bags({"DoC": list(rng.random(10))}, "d1")])
        latex = main_tables._results_latex_table(df, METRICS, False, ["d1", "d2"], methods=self.SQS)
        labels = [METHOD_LATEX_LABELS[m] for m in self.SQS]
        positions = [latex.index(f"\\rotatebox{{90}}{{{label}}}") for label in labels]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("DoC", latex)
        self.assertIn(main_tables.EMPTY_CELL, latex)
        # the average rank of a row leaves out the method without a score there
        mean = _mean(df.loc[df["method"] != "DoC"])
        ranks = main_tables.average_ranks(mean, self.SQS, METRICS)
        self.assertTrue(np.isfinite(ranks[("SQS-Hbs-KDEy", "acc_err")]))

    def test_bold_and_daggers_within_groups(self):
        groups = [self.SQS[i : i + 2] for i in (0, 2, 4)]
        # PACC versions far better than KDEy on SQS-H, worse on PQ; SQS-Hbs-KDEy missing on d2
        scores = {"SQS-H": 0.1, "SQS-H-KDEy": 0.5, "PQ": 0.9, "PQ-KDEy": 0.6, "SQS-Hbs": 0.3, "SQS-Hbs-KDEy": 0.2}
        rng = np.random.default_rng(4)
        df = pd.concat(
            [
                _bags({m: list(v + 0.01 * rng.random(30)) for m, v in scores.items()}, "d1"),
                _bags({m: list(v + 0.01 * rng.random(30)) for m, v in scores.items() if m != "SQS-Hbs-KDEy"}, "d2"),
            ]
        )
        mean = _mean(df)
        styles = main_tables._cell_styles(mean, METRICS, groups=groups)
        for row in mean.index:
            is_bold = {m: "bold" in styles.loc[row, (m, "acc_err")] for m in self.SQS}
            self.assertTrue(is_bold["SQS-H"] and not is_bold["SQS-H-KDEy"])
            self.assertTrue(is_bold["PQ-KDEy"] and not is_bold["PQ"])
            if row[1] == "d1":
                self.assertTrue(is_bold["SQS-Hbs-KDEy"] and not is_bold["SQS-Hbs"])
            else:
                # no bold in a group with a single value
                self.assertFalse(is_bold["SQS-Hbs"])
        # without groups, one bold per row (SQS-H, the best of the row)
        plain = main_tables._cell_styles(mean, METRICS)
        for row in mean.index:
            self.assertEqual([m for m in self.SQS if "bold" in plain.loc[row, (m, "acc_err")]], ["SQS-H"])
        # no dagger marks since 2026-11-27
        latex = main_tables._results_latex_table(df, METRICS, False, ["d1", "d2"], methods=self.SQS, groups=groups)
        self.assertNotIn("\\dag", latex)
        # equal values within a group: the other one is marked
        same = df.copy()
        same.loc[same["method"] == "SQS-H-KDEy", "acc_err"] = same.loc[same["method"] == "SQS-H", "acc_err"].to_numpy()
        same_mean = _mean(same)
        markers = main_tables._significance_markers(same, ["classifier", "dataset"], same_mean, groups[0], METRICS)
        self.assertTrue(markers[("SQS-H-KDEy", "acc_err")].all() or markers[("SQS-H", "acc_err")].all())

    def test_win_tie_loss_within_groups(self):
        groups = [self.SQS[i : i + 2] for i in (0, 2, 4)]
        rng = np.random.default_rng(5)
        scores = {"SQS-H": 0.1, "SQS-H-KDEy": 0.5, "PQ": 0.9, "PQ-KDEy": 0.6, "SQS-Hbs": 0.3, "SQS-Hbs-KDEy": 0.3}
        df = pd.concat(
            [_bags({m: list(v + 0.01 * rng.random(30)) for m, v in scores.items()}, d) for d in ("d1", "d2", "d3")]
        )
        same = df["method"] == "SQS-Hbs-KDEy"
        df.loc[same, ["acc_err", "winkler"]] = df.loc[df["method"] == "SQS-Hbs", ["acc_err", "winkler"]].to_numpy()
        mean = _mean(df)
        counts = main_tables.group_win_tie_loss(df, ["classifier", "dataset"], mean, groups, METRICS)
        for metric in METRICS:
            self.assertEqual(counts[("SQS-H", metric)], (3, 0, 0))
            self.assertEqual(counts[("SQS-H-KDEy", metric)], (0, 0, 3))
            self.assertEqual(counts[("PQ-KDEy", metric)], (3, 0, 0))
            self.assertEqual(counts[("PQ", metric)], (0, 0, 3))
            self.assertEqual(counts[("SQS-Hbs", metric)], (0, 3, 0))
            self.assertEqual(counts[("SQS-Hbs-KDEy", metric)], (0, 3, 0))
        latex = main_tables._results_latex_table(
            df, METRICS, False, ["d1", "d2", "d3"], methods=self.SQS, groups=groups
        )
        for outcome in ("Wins", "Ties", "Losses"):
            self.assertIn(f"{outcome} vs partner", latex)
        self.assertIn("Avg.\\ rank", latex)

    def test_cli_selection(self):
        from types import SimpleNamespace

        pargs = SimpleNamespace(methods=self.SQS, include=None, table_dir=None)
        self.assertEqual(main_tables._selected_methods(pargs), self.SQS)
        self.assertTrue(main_tables._table_dir(pargs).endswith(os.path.join("main", main_tables.METHODS_DIR)))
        with self.assertRaises(ValueError):
            main_tables._selected_methods(SimpleNamespace(methods=self.SQS, include=["DoC"], table_dir=None))
        with self.assertRaises(ValueError):
            main_tables._selected_methods(SimpleNamespace(methods=["nope"], include=None, table_dir=None))
        self.assertIsNone(main_tables._selected_methods(SimpleNamespace(methods=None, include=None, table_dir=None)))
        grouped = SimpleNamespace(methods=None, include=None, table_dir=None, groups=["SQS-H,SQS-H-KDEy", "PQ,PQ-KDEy"])
        self.assertEqual(main_tables._selected_groups(grouped), [["SQS-H", "SQS-H-KDEy"], ["PQ", "PQ-KDEy"]])
        self.assertEqual(main_tables._selected_methods(grouped), ["SQS-H", "SQS-H-KDEy", "PQ", "PQ-KDEy"])
        with self.assertRaises(ValueError):
            main_tables._selected_methods(SimpleNamespace(methods=["PQ"], include=None, table_dir=None, groups=["PQ"]))


class TestIncludedMethods(unittest.TestCase):
    def test_included_method_sits_next_to_its_sibling(self):
        # since 2026-11-26 the BayCAP-KDEy of the main tables is BayCAP-KDEy-h-inst-cb-tcal-keep, which follows
        # BayCAP-KDEy-h-inst in the order of the stored methods
        methods = main_tables.table_method_names(("BayCAP-KDEy-h-inst",))
        self.assertEqual(len(methods), N + 1)
        i = methods.index("BayCAP-KDEy-h-inst")
        self.assertEqual(methods[i + 1], "BayCAP-KDEy-h-inst-cb-tcal-keep")
        self.assertEqual(main_tables.table_method_names(), METHODS)

    def test_kdey_labels(self):
        # since 2026-11-26, BayCAP-KDEy is BayCAP-KDEy-h-inst-cb-tcal-keep (from WP-31, BayCAP-KDEy-h-inst), and the cell pushforwards keep their own labels, also together
        both = pd.MultiIndex.from_product(
            [["acc_err"], ["BayCAP-KDEy-h-real", "BayCAP-KDEy-h-inst", "BayCAP-KDEy-mlp-real"]],
            names=["metric", "method"],
        )
        labels = list(main_tables._latex_display_columns(both).get_level_values("method"))
        self.assertEqual(labels, ["\\bcap{}-KDEy-h-real", "\\bcapkdey{}-h-inst", "\\bcap{}-KDEy-mlp-real"])

    def test_table_with_an_included_method(self):
        methods = main_tables.table_method_names(("BayCAP-KDEy-h-real",))
        rng = np.random.default_rng(2)
        df = pd.concat([_bags({m: list(rng.random(10)) for m in methods}, d) for d in ("d1", "d2")])
        latex = main_tables._results_latex_table(df, METRICS, False, ["d1", "d2"], ("BayCAP-KDEy-h-real",))
        self.assertIn(f"\\multicolumn{{{N + 1 - B}}}{{c|}}{{Our methods}}", latex)
        self.assertEqual(latex.count("\\rotatebox{90}{\\bcap{}-KDEy-h-real}"), 2)
        self.assertEqual(latex.count("\\rotatebox{90}{\\bcapkdey}"), 2)
        # without --include the extra method is not shown even if stored
        latex = main_tables._results_latex_table(df, METRICS, False, ["d1", "d2"])
        self.assertNotIn("-h}", latex)
