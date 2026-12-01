import re
import unittest

import numpy as np
import pandas as pd

from uncawe.experiments.methods import get_method_names
from uncawe.tables import main as main_tables
from uncawe.tables import sqs_kdey

GREEN = main_tables._green_to_white_hex(1.0).lstrip("#").upper()


def _frame(n_bags: int = 20) -> pd.DataFrame:
    """One row (LR, a): SQS-H clearly better than SQS-H-KDEy, SQS-Hbs and SQS-Hbs-KDEy tied with SQS-Hbs-KDEy lower
    on average, PQ-KDEy clearly better than PQ."""
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n_bags):
        base = rng.random() * 0.1
        values = {
            "SQS-H": base,
            "SQS-H-KDEy": base + 0.05,
            "SQS-Hbs": base + rng.random() * 0.001,
            "SQS-Hbs-KDEy": base + rng.normal() * 0.001 + 0.0001,
            "PQ": 0.3 + rng.random() * 0.01,
            "PQ-KDEy": 0.2 + rng.random() * 0.01,
        }
        rows.extend(
            {"classifier": "LR", "dataset": "a", "method": m, "acc_err": v, "winkler": v} for m, v in values.items()
        )
    return pd.DataFrame(rows)


def _cells(latex: str) -> list[str]:
    row = next(line for line in latex.splitlines() if line.startswith("LR & a & "))
    return row.removesuffix(" \\\\").split(" & ")[2:]


class SqsKdeyTableTest(unittest.TestCase):
    def test_methods_and_labels(self):
        self.assertLessEqual(set(sqs_kdey.METHODS), set(get_method_names()))
        self.assertEqual(sqs_kdey.METHODS, ("SQS-H", "SQS-H-KDEy", "SQS-Hbs", "SQS-Hbs-KDEy", "PQ", "PQ-KDEy"))
        latex = sqs_kdey.results_latex(_frame(), show_std=False, dataset_order=["a"])
        # an ablation table: both versions name their quantifier (user's decision of 2026-11-29)
        self.assertEqual(set(sqs_kdey.LABELS), set(sqs_kdey.METHODS))
        for label in sqs_kdey.LABELS.values():
            self.assertEqual(latex.count(f"\\rotatebox{{90}}{{{label}}}"), 2, label)

    def test_ae_and_w_side_by_side(self):
        latex = sqs_kdey.results_latex(_frame(), show_std=False, dataset_order=["a"])
        self.assertIn("\\multicolumn{6}{c|}{$\\mathrm{AE}$} & \\multicolumn{6}{c}{$\\mathcal{W}$}", latex)
        self.assertEqual(len(_cells(latex)), 12)
        self.assertNotIn("Our methods", latex)
        self.assertNotIn("Baseline methods", latex)

    def test_vertical_line_after_each_pair(self):
        latex = sqs_kdey.results_latex(_frame(), show_std=False, dataset_order=["a"])
        pair = main_tables.NUMERIC_COLUMN * 2
        self.assertIn("\\begin{tabular}{ll" + "|".join([pair] * 6) + "}", latex)
        header = next(line for line in latex.splitlines() if "\\rotatebox{90}" in line)
        aligns = re.findall(r"\\multicolumn\{1\}\{(c\|?)\}", header)
        self.assertEqual(aligns, ["c", "c|"] * 5 + ["c", "c"])

    def test_green_and_dagger_per_pair(self):
        latex = sqs_kdey.results_latex(_frame(), show_std=False, dataset_order=["a"])
        cells = _cells(latex)
        green = [GREEN in cell for cell in cells]
        dagger = [main_tables.DAGGER_MARK in cell for cell in cells]
        # per metric: SQS-H better (green, no dagger); SQS-Hbs tied (green on the lower mean, KDEy, dagger on both);
        # PQ-KDEy better (green, no dagger)
        expected_green = [True, False, False, True, False, True]
        expected_dagger = [False, False, True, True, False, False]
        self.assertEqual(green, expected_green * 2)
        self.assertEqual(dagger, expected_dagger * 2)
        # the cells without the dagger keep its width, so that the centred numbers stay aligned
        phantom = [main_tables.PHANTOM_DAGGER_MARK in cell for cell in cells]
        self.assertEqual(phantom, [not d for d in expected_dagger] * 2)
        self.assertNotIn("\\bfseries", latex)

    def test_best_average_rank_in_green(self):
        latex = sqs_kdey.results_latex(_frame(), show_std=False, dataset_order=["a"])
        row = next(line for line in latex.splitlines() if "Avg.\\ rank" in line)
        cells = row.removesuffix(" \\\\").split(" & ")[1:]
        # the better of each pair: SQS-H (1 against 4), SQS-Hbs-KDEy (2 against 3), PQ-KDEy (5 against 6)
        self.assertEqual([GREEN in cell for cell in cells], [True, False, False, True, False, True] * 2)
        self.assertNotIn("\\bfseries", row)

    def test_wins_against_partner(self):
        latex = sqs_kdey.results_latex(_frame(), show_std=False, dataset_order=["a"])
        self.assertIn("Wins vs partner", latex)


if __name__ == "__main__":
    unittest.main()
