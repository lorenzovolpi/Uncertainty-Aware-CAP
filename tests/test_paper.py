import os
import re
import tempfile
import unittest
from unittest.mock import patch

from uncawe import paper
from uncawe.tables.common import METHOD_LATEX_PREAMBLE

MAKEFILE = os.path.join(os.path.dirname(__file__), os.pardir, "Makefile")


def _make_experiments() -> dict[str, str]:
    with open(MAKEFILE) as f:
        return {
            m.group(1): m.group(2).strip() for m in re.finditer(r"^EXP_([\w-]+)\s*:=\s*(.+)$", f.read(), re.MULTILINE)
        }


class TestManifest(unittest.TestCase):
    def test_commands_are_the_make_targets(self):
        experiments = _make_experiments()
        for command in paper.with_prerequisites(paper.COMMANDS):
            with self.subTest(target=command.target):
                self.assertEqual(experiments[command.target], command.module)
        self.assertEqual(experiments["paper"], "python -m uncawe.paper --generate --collect")

    def test_every_artefact_command_is_run(self):
        self.assertLessEqual({artefact.command for artefact in paper.ARTEFACTS}, set(paper.COMMANDS))
        self.assertEqual(len(set(paper.COMMANDS)), len(paper.COMMANDS))

    def test_destinations_are_unique(self):
        destinations = [d for artefact in paper.ARTEFACTS for _, d in artefact.files()]
        self.assertEqual(len(destinations), len(set(destinations)))

    def test_the_list(self):
        names = [a.paper_name() for a in paper.ARTEFACTS]
        self.assertEqual(sum(a.kind == "tables" for a in paper.ARTEFACTS), 6 + 3 + 3 + 3 + 1 + 3)
        self.assertIn("binary_classic_vanilla_accuracy.tex", names)
        self.assertIn("sqs_kdey_classic_macro-F1.tex", names)
        self.assertIn("amplitude_vs_coverage", names)
        self.assertIn("amplitude_vs_coverage_zoom", names)
        self.assertIn("main_classic_macro-F1_rank.tex", names)
        self.assertIn("main_classic_vanilla_accuracy_acc_err.tex", names)
        self.assertNotIn("main_classic_vanilla_accuracy.tex", names)
        self.assertIn("tau_select_compact_macro-K.tex", names)
        figure = next(a for a in paper.ARTEFACTS if a.name == "amplitude_vs_coverage")
        self.assertEqual(
            figure.files(),
            [
                (f"{figure.source}.pdf", "paper/figures/amplitude_vs_coverage.pdf"),
                (f"{figure.source}.png", "paper/figures/amplitude_vs_coverage.png"),
            ],
        )

    def test_argv_runs_the_module_with_its_args(self):
        self.assertEqual(paper.MAIN.argv()[1:], ["-m", "uncawe.tables.main", "--classic", "--tables", "--no-std"])
        self.assertEqual(paper.MAIN.make(), 'make run-tables-main ARGS="--tables --no-std"')
        self.assertEqual(paper.AVC.make(), "make run-plot-avc")

    def test_items_have_their_make_targets(self):
        experiments = _make_experiments()
        self.assertEqual([command for command, _ in paper.ITEMS.values()], list(paper.COMMANDS))
        self.assertIn("table-main", paper.ITEMS)
        self.assertIn("table-rank", paper.ITEMS)
        self.assertIn("plot-avc", paper.ITEMS)
        self.assertIn("table-binary", paper.ITEMS)
        for name, (command, artefacts) in paper.ITEMS.items():
            with self.subTest(item=name):
                self.assertEqual(
                    experiments[f"paper-{name}"], f"python -m uncawe.paper --generate --collect --only {name}"
                )
                self.assertTrue(artefacts)
                self.assertTrue(all(a.command == command for a in artefacts))
        self.assertEqual(sum(len(a) for _, a in paper.ITEMS.values()), len(paper.ARTEFACTS))

    def test_sqs_methods_are_the_kdey_versions(self):
        # user's decision of 2026-11-29 (also on 2026-11-26; the PACC versions from 2026-11-27 to 2026-11-28)
        from uncawe.experiments.methods import SQS_KDEY_VARIANTS
        from uncawe.plots import shift_profile
        from uncawe.tables import main as main_tables

        kdey, pacc = tuple(SQS_KDEY_VARIANTS), tuple(SQS_KDEY_VARIANTS.values())
        self.assertEqual(paper.SQS_PACC, pacc)
        for command in (paper.BINFORM_SIDE_PRIOR, paper.TARGET_SIZE_SCORES):
            with self.subTest(target=command.target):
                excluded = command.args[command.args.index("--exclude-methods") + 1 :]
                # the PACC versions are left out of the paper's figures, and, in the violins, the untempered BayCAP
                # methods (user's decision of 2026-11-28), and SQS-S and SQS-H since 2026-11-28, when AC was added
                # (their KDEy versions since 2026-11-29), and the E4.4 figures draw the methods of the violins
                pop_sample = () if command is paper.BINFORM_SIDE_PRIOR else paper.E44_TCAL_LEFT_OUT
                self.assertEqual(
                    list(excluded),
                    ["SQS-B", *pacc, *paper.E55_UNTEMPERED, *pop_sample, *paper.E55_DROPPED_REFERENCES],
                )
        self.assertEqual(paper.E55_DROPPED_REFERENCES, ("PQ-KDEy", "SQS-H-KDEy"))
        self.assertTrue(set(kdey) <= set(main_tables.MAIN_METHODS))
        self.assertFalse(set(pacc) & set(main_tables.MAIN_METHODS))
        self.assertIn("SQS-Hbs-KDEy", shift_profile.DEFAULT_METHODS)
        self.assertFalse(set(pacc) & set(shift_profile.DEFAULT_METHODS))
        # E6.2 with KDEy (PQ-KDEy-rho*), its CSV and figure under kdey/
        for command in (paper.PQ_RHO, paper.PQ_RHO_TABLES):
            self.assertEqual(command.args[command.args.index("--quantifier") + 1], "kdey")
        figure = next(a for a in paper.ARTEFACTS if a.command == paper.PQ_RHO)
        self.assertEqual(figure.source, "plots/pq_rho/kdey/pq_rho_ae_w_vanilla_accuracy")

    def test_prerequisites_run_first(self):
        order = paper.with_prerequisites(paper.COMMANDS)
        for command, needed in paper.PREREQUISITES.items():
            for prerequisite in needed:
                self.assertLess(order.index(prerequisite), order.index(command))
        self.assertEqual(paper.with_prerequisites([paper.PQ_RHO]), [paper.PQ_RHO_TABLES, paper.PQ_RHO])
        self.assertEqual(len(order), len(set(order)))

    def test_one_colour_per_method_in_every_figure(self):
        # user's decision of 2026-11-28: the colours of the shift profile, shared by every figure of the paper
        from uncawe.plots import amplitude_vs_coverage, binform_side_prior, shift_profile, target_size_scores
        from uncawe.plots.common import METHOD_COLORS

        expected = {
            "AC-LSB": "#0072B2",
            # SQS-Hbs with KDEy since 2026-11-29 (user's decision), with the colour of the PACC version before
            "SQS-Hbs-KDEy": "#B279A2",
            "SQS-B": "#F58518",
            "SQS-H-KDEy": "#E6A700",
            "BayesCAP-Hf-real-tcal": "#E45756",
            "BayCAP-KDEy-h-inst-cb-tcal-keep": "#54A24B",
        }
        self.assertEqual({method: METHOD_COLORS[method] for method in expected}, expected)
        for module in (shift_profile, binform_side_prior, target_size_scores, amplitude_vs_coverage):
            self.assertIs(module.METHOD_COLORS, METHOD_COLORS)
        self.assertFalse(hasattr(shift_profile, "SHIFT_PROFILE_COLORS"))
        # the methods of the coverage vs amplitude figure have distinct colours
        colours = [METHOD_COLORS[method].upper() for method in amplitude_vs_coverage.PLOT_METHODS]
        self.assertEqual(len(set(colours)), len(colours))

    def test_figures_use_the_plot_labels_of_common(self):
        # user's decision of 2026-11-28: the naming of plots/common.py:METHOD_PLOT_LABELS in every figure of the paper
        import matplotlib.pyplot as plt

        from uncawe.plots import shift_profile, target_size_scores
        from uncawe.plots.common import method_plot_label

        methods = ["AC-LSB", "SQS-Hbs", "BayesCAP-Hf-real-tcal", "BayCAP-KDEy-h-inst-cb-tcal-keep"]
        fig = plt.figure()
        target_size_scores._legend(fig, methods, 1)
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        plt.close(fig)
        self.assertEqual(labels, [method_plot_label(m) for m in methods])
        self.assertIn("BayCAP-ACC$^{(\\mathrm{hier})}$", labels)
        self.assertIs(shift_profile.method_plot_label, method_plot_label)

    def test_target_size_times_are_in_the_paper_set(self):
        # user's decision of 2026-11-28
        from uncawe.plots import target_size_scores

        _, artefacts = paper.ITEMS["plot-target-size-scores"]
        names = [os.path.basename(a.source) for a in artefacts]
        self.assertEqual(
            names,
            ["target_size_u-scores", "target_size_v-scores", "target_size_times"],
        )
        self.assertEqual([f"target_size_{name}" for name in target_size_scores.parse_args([]).figures], names)

    def test_predist_figures_are_the_paper_samples(self):
        # user's decision of 2026-11-28: three test bags of E6.1, redrawn by make run-plot-predist
        from uncawe.plots import predist as predist_plots

        self.assertEqual(_make_experiments()["plot-predist"], paper.PREDIST.module)
        self.assertEqual(paper.PREDIST.args, ("--quantifier", "kdey"))
        _, artefacts = paper.ITEMS["plot-predist"]
        expected = []
        for spec in predist_plots.PAPER_SAMPLES:
            dataset, classifier, sample_id = predist_plots.parse_sample(spec)
            expected.append(f"plots/predist/{dataset}/vanilla_accuracy_{classifier}_PrediQuant-KDEy_{sample_id:02d}")
        self.assertEqual([a.source for a in artefacts], expected)
        self.assertEqual(
            [a.paper_name() for a in artefacts],
            [
                "predist_centre_academic-success_LR_00",
                "predist_vertex_page_block_LR_01",
                "predist_random_page_block_LR_04",
            ],
        )

    def test_sqs_h_is_in_the_times_figure_only(self):
        # user's decision of 2026-11-30
        from uncawe.plots import target_size_scores

        args = target_size_scores.parse_args(list(paper.TARGET_SIZE_SCORES.args))
        self.assertEqual(args.times_include, ["SQS-H-KDEy"])
        self.assertIn("SQS-H-KDEy", args.exclude_methods)

    def test_target_size_figures_draw_the_methods_of_the_violins(self):
        from uncawe.experiments.target_size import E44_METHODS

        excluded = set(paper.TARGET_SIZE_SCORES.args[paper.TARGET_SIZE_SCORES.args.index("--exclude-methods") + 1 :])
        drawn = [method for method in E44_METHODS if method not in excluded]
        self.assertEqual(drawn, ["BayesCAP-Hf-real-tcal", "BayCAP-KDEy-h-inst-cb-tcal-keep", "AC-LSB", "SQS-Hbs-KDEy"])
        # in the order of the violins (user's decision of 2026-11-28)
        from uncawe.plots import binform_side_prior, target_size_scores

        in_plot = [method for method in target_size_scores.PLOT_ORDER if method in drawn]
        self.assertEqual(
            in_plot, ["AC-LSB", "SQS-Hbs-KDEy", "BayesCAP-Hf-real-tcal", "BayCAP-KDEy-h-inst-cb-tcal-keep"]
        )
        args = paper.BINFORM_SIDE_PRIOR.args
        violins = [
            method for method, *_ in binform_side_prior.violin_cells(args[args.index("--exclude-methods") + 1 :])
        ]
        self.assertEqual(in_plot, [method for method in dict.fromkeys(violins) if method in drawn])

    def test_sqs_b_is_left_out_of_the_figures(self):
        for command in (paper.SHIFT_PROFILE, paper.BINFORM_SIDE_PRIOR, paper.TARGET_SIZE_SCORES):
            with self.subTest(target=command.target):
                index = command.args.index("--exclude-methods")
                self.assertEqual(command.args[index + 1], "SQS-B")


class TestCollect(unittest.TestCase):
    def _write_sources(self, root, artefacts):
        for artefact in artefacts:
            for source, _ in artefact.files():
                os.makedirs(os.path.dirname(os.path.join(root, source)), exist_ok=True)
                with open(os.path.join(root, source), "w") as f:
                    f.write(source)

    def test_collect_copies_and_removes_stale_files(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_sources(root, paper.ARTEFACTS)
            stale = os.path.join(root, "paper", "tables", "old_table.tex")
            os.makedirs(os.path.dirname(stale))
            open(stale, "w").close()
            copied = paper.collect(root)
            self.assertFalse(os.path.exists(stale))
            self.assertEqual(len(copied), sum(len(a.files()) for a in paper.ARTEFACTS))
            with open(os.path.join(root, "paper", "figures", "amplitude_vs_coverage.png")) as f:
                self.assertEqual(f.read(), "plots/main/amplitude_vs_coverage/classic_vanilla_accuracy.png")
            with open(os.path.join(root, "paper", "macros.tex")) as f:
                self.assertEqual(f.read().strip(), METHOD_LATEX_PREAMBLE)

    def test_collect_of_one_item_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_sources(root, paper.ARTEFACTS)
            paper.collect(root)
            other = os.path.join(root, "paper", "figures", "amplitude_vs_coverage.png")
            _, artefacts = paper.ITEMS["table-main"]
            source = os.path.join(root, artefacts[0].source)
            with open(source, "w") as f:
                f.write("new")
            copied = paper.collect(root, artefacts, clean=False)
            self.assertEqual(len(copied), len(artefacts))
            self.assertTrue(os.path.exists(other))
            with open(os.path.join(root, artefacts[0].files()[0][1])) as f:
                self.assertEqual(f.read(), "new")

    def test_kind_selects_the_commands_and_artefacts_of_one_kind(self):
        # user's request of 2026-11-28: make run-paper-tables and make run-paper-plots
        experiments = _make_experiments()
        self.assertEqual(experiments["paper-tables"], "python -m uncawe.paper --generate --collect --kind tables")
        self.assertEqual(experiments["paper-plots"], "python -m uncawe.paper --generate --collect --kind figures")
        commands, artefacts = paper.kind_selection("tables")
        self.assertEqual(
            commands,
            (paper.MAIN, paper.RANK, paper.TAU_SELECT, paper.COVERAGE_AMPLITUDE, paper.BINARY, paper.SQS_KDEY_TABLE),
        )
        self.assertTrue(all(a.kind == "tables" for a in artefacts))
        commands, artefacts = paper.kind_selection("figures")
        self.assertEqual(set(commands) | set(paper.kind_selection("tables")[0]), set(paper.COMMANDS))
        self.assertEqual(len(artefacts), sum(a.kind == "figures" for a in paper.ARTEFACTS))
        # the figures still run the tables they read first
        self.assertIn(paper.PQ_RHO_TABLES, paper.with_prerequisites(commands))
        with patch.object(paper, "generate") as generate, patch.object(paper, "collect", return_value=[]) as collect:
            paper.main(["--generate", "--collect", "--kind", "figures"])
        generate.assert_called_once_with(commands)
        self.assertEqual(collect.call_args.kwargs["kinds"], ("figures",))
        self.assertEqual(collect.call_args.kwargs["artefacts"], artefacts)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            paper.main(["--generate", "--kind", "tables", "--only", "table-main"])

    def test_collect_of_one_kind_keeps_the_other(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_sources(root, paper.ARTEFACTS)
            paper.collect(root)
            stale_figure = os.path.join(root, "paper", "figures", "old.png")
            stale_table = os.path.join(root, "paper", "tables", "old.tex")
            for path in (stale_figure, stale_table):
                open(path, "w").close()
            _, artefacts = paper.kind_selection("tables")
            paper.collect(root, artefacts, kinds=("tables",))
            self.assertFalse(os.path.exists(stale_table))
            self.assertTrue(os.path.exists(stale_figure))
            self.assertTrue(os.path.exists(os.path.join(root, "paper", "figures", "amplitude_vs_coverage.png")))

    def test_missing_source_stops_before_copying(self):
        with tempfile.TemporaryDirectory() as root:
            self._write_sources(root, paper.ARTEFACTS[1:])
            kept = os.path.join(root, "paper", "tables", "kept.tex")
            os.makedirs(os.path.dirname(kept))
            open(kept, "w").close()
            with self.assertRaises(FileNotFoundError):
                paper.collect(root)
            self.assertTrue(os.path.exists(kept))


if __name__ == "__main__":
    unittest.main()
