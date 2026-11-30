r"""The tables and figures of the extended paper, regenerated together and collected in one folder (user's decision of
2026-11-24; the list is documented in ``docs/paper.md``).

``ARTEFACTS`` lists every tabular and figure the paper shows, with the command that produces it (``COMMANDS``, each
the ``EXP_<target>`` of the ``Makefile`` with its ``ARGS``) and the file it is copied from, under
``<OUT_DIR>/uncawe``. ``--generate`` runs every command once, in order, and stops at the first failure; ``--collect``
copies the artefacts into ``<OUT_DIR>/uncawe/paper/``: the tabulars in ``tables/``, the figures (pdf and png) in
``figures/``, and the LaTeX macros of the method names (``tables/common.py:METHOD_LATEX_MACROS``), which the tabulars
use, in ``macros.tex``. The two subfolders are emptied first, so they hold exactly the artefacts of the list; a
missing source stops the collection before anything is copied.

Every table and figure scores the realised table of each bag (``true_cts``), as ``main`` does.

On ``bcuda``: ``make run-paper`` (generate and collect), then ``make pull PULL_DIRS=paper``.

One table or figure at a time (user's request of 2026-11-26): ``--only <item>`` (``ITEMS``, one per command, named
``table-<name>`` or ``plot-<name>`` after its ``make`` target) runs that command and copies only its artefacts,
overwriting them in the paper folder and leaving the others in place; ``make run-paper-<item>`` (e.g.
``make run-paper-table-main``), then ``make pull PULL_DIRS=paper``.

Only the tables or only the figures (user's request of 2026-11-28): ``--kind tables`` or ``--kind figures``
(``kind_selection``) runs the commands of that kind (with the tables a figure reads first, ``PREREQUISITES``), empties
that subfolder of the paper folder and collects it again, leaving the other subfolder in place; ``make
run-paper-tables`` and ``make run-paper-plots``.
"""

import os
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from dataclasses import dataclass

from uncawe import env
from uncawe.config import get_acc_names
from uncawe.experiments.predist_config import QUANTIFIERS as PREDIST_QUANTIFIERS
from uncawe.tables.common import METHOD_LATEX_PREAMBLE

PAPER_DIR = "paper"
FIGURE_FORMATS = ("pdf", "png")


@dataclass(frozen=True)
class Command:
    """A ``make run-<target>`` with its ``ARGS``: ``module`` is the ``EXP_<target>`` of the ``Makefile``."""

    target: str
    module: str
    args: tuple[str, ...] = ()

    def argv(self) -> list[str]:
        return [sys.executable, "-m", *self.module.split()[2:], *self.args]

    def make(self) -> str:
        return f'make run-{self.target} ARGS="{" ".join(self.args)}"' if self.args else f"make run-{self.target}"


@dataclass(frozen=True)
class Artefact:
    """One tabular (``kind="tables"``, ``source`` with its ``.tex``) or one figure (``kind="figures"``, ``source``
    without extension, copied in every format of ``FIGURE_FORMATS``); ``source`` is relative to ``<OUT_DIR>/uncawe``
    and ``name`` is its name in the paper folder (the source name, unless the paper renames it)."""

    kind: str
    source: str
    command: Command
    name: str | None = None

    def paper_name(self) -> str:
        return self.name or os.path.basename(self.source)

    def files(self) -> list[tuple[str, str]]:
        """Pairs of (source, destination) paths relative to ``<OUT_DIR>/uncawe``."""
        destination = os.path.join(PAPER_DIR, self.kind, self.paper_name())
        if self.kind == "tables":
            return [(self.source, destination)]
        return [(f"{self.source}.{fmt}", f"{destination}.{fmt}") for fmt in FIGURE_FORMATS]


MAIN = Command("tables-main", "python -m uncawe.tables.main --classic", ("--tables", "--no-std"))
RANK = Command("tables-rank", "python -m uncawe.tables.rank --classic", ("--tables",))
TAU_SELECT = Command("tables-tau-select", "python -m uncawe.tables.tau_select", ("--tables",))
COVERAGE_AMPLITUDE = Command(
    "tables-coverage-amplitude", "python -m uncawe.tables.coverage_amplitude --classic", ("--tables",)
)
# the binary datasets only: DoC, QuAcc, LEAP, AC, CBPE and BayCAP-KDEy (user's request of 2026-11-26)
BINARY = Command("tables-binary", "python -m uncawe.tables.binary --classic", ("--tables", "--no-std"))
# the SQS methods with PACC and with KDEy, pair by pair (user's decision of 2026-11-29)
SQS_KDEY_TABLE = Command("tables-sqs-kdey", "python -m uncawe.tables.sqs_kdey --classic", ("--tables", "--no-std"))
AVC = Command("plot-avc", "python -m uncawe.plots.amplitude_vs_coverage --domain classic")
# SQS-B left out of the shift profile, the violins of E5.5 and the figures of E4.4 (user's decision of 2026-11-25)
SHIFT_PROFILE = Command(
    "plot-shift-profile",
    "python -m uncawe.plots.shift_profile --domain classic",
    ("--figures", "pooled", "--exclude-methods", "SQS-B"),
)
# the SQS methods of the paper are those with KDEy as quantifier (card WP-36), the defaults of
# tables/main.py:MAIN_METHODS and of the plots since 2026-11-29 (user's decision; also on 2026-11-26; with PACC from
# 2026-11-27 to 2026-11-28): the violins of E5.5 and the figures of E4.4 leave out the PACC versions (passed with the
# other methods left out, since --exclude-methods replaces the default of the plots), and the figure of E6.2 is that of
# PQ-KDEy-rho*
SQS_PACC = ("SQS-H", "SQS-Hbs", "PQ")
# the violins of E5.5 show BayCAP-Hf and BayCAP-KDEy with tau selected inside the fit (WP-34) in place of these
# untempered methods (user's decision of 2026-11-28; plots/binform_side_prior.py:UNTEMPERED_BASES)
E55_UNTEMPERED = ("BayesCAP-Hf-real", "BayCAP-KDEy-h-inst", "BayCAP-KDEy-h-inst-cb")
# SQS-S and SQS-H are left out of the violins since 2026-11-28 (user's decision), when AC was added (their KDEy
# versions since 2026-11-29; E5.5 and E4.4 run only SQS-Hbs-KDEy of the three)
E55_DROPPED_REFERENCES = ("PQ-KDEy", "SQS-H-KDEy")
BINFORM_SIDE_PRIOR = Command(
    "plot-binform-side-prior",
    "python -m uncawe.plots.binform_side_prior",
    (
        "--figures",
        "pair-violins",
        "--groups",
        "all",
        "--metrics",
        "vanilla_accuracy",
        "--exclude-methods",
        "SQS-B",
        *SQS_PACC,
        *E55_UNTEMPERED,
        *E55_DROPPED_REFERENCES,
    ),
)
# E6.2 with KDEy (PQ-KDEy-rho*, under kdey/) since 2026-11-29 (user's decision; also on 2026-11-26; with PACC before)
PQ_RHO = Command(
    "plot-pq-rho", "python -m uncawe.plots.pq_rho", ("--metrics", "vanilla_accuracy", "--quantifier", "kdey")
)
# since 2026-11-28 (user's decision) the E4.4 figures draw the methods of the E5.5 violins: AC, SQS-Hbs and BayCAP-Hf
# and BayCAP-KDEy with tau selected inside the fit; BayCAP-pop and BayCAP-sample (WP-34) are left out with them
E44_TCAL_LEFT_OUT = ("BayesCAP-tcal", "BayesCAP-real-tcal")
# SQS-H (SQS-H-KDEy) in the times figure only, not in the score figures (user's decision of 2026-11-30)
E44_TIMES_ONLY = ("SQS-H-KDEy",)
TARGET_SIZE_SCORES = Command(
    "plot-target-size-scores",
    "python -m uncawe.plots.target_size_scores",
    (
        "--times-include",
        *E44_TIMES_ONLY,
        "--exclude-methods",
        "SQS-B",
        *SQS_PACC,
        *E55_UNTEMPERED,
        *E44_TCAL_LEFT_OUT,
        *E55_DROPPED_REFERENCES,
    ),
)
# E6.1, three test bags of the distance diagnostic (user's decision of 2026-11-28; plots/predist.py:PAPER_SAMPLES)
# with KDEy(MLP) as quantifier since 2026-11-29 (user's decision; PrediQuant-KDEy, run on the two pairs of the bags);
# before, PACC(MLP), whose results are kept
PREDIST_QUANTIFIER = "kdey"
PREDIST_METHOD = PREDIST_QUANTIFIERS[PREDIST_QUANTIFIER][0]
PREDIST = Command("plot-predist", "python -m uncawe.plots.predist", ("--quantifier", PREDIST_QUANTIFIER))
# the tables whose CSV a figure reads, run before it (by --generate, also with --only): the per-pair CSV of E6.2 and
# that of the E5.5 violins
PQ_RHO_TABLES = Command("tables-pq-rho", "python -m uncawe.tables.pq_rho", ("--tables", "--quantifier", "kdey"))
BINFORM_SIDE_PRIOR_TABLES = Command(
    "tables-binform-side-prior", "python -m uncawe.tables.binform_side_prior", ("--tables",)
)
PREREQUISITES = {PQ_RHO: (PQ_RHO_TABLES,), BINFORM_SIDE_PRIOR: (BINFORM_SIDE_PRIOR_TABLES,)}
COMMANDS = (
    MAIN,
    RANK,
    TAU_SELECT,
    COVERAGE_AMPLITUDE,
    BINARY,
    SQS_KDEY_TABLE,
    AVC,
    SHIFT_PROFILE,
    BINFORM_SIDE_PRIOR,
    PQ_RHO,
    TARGET_SIZE_SCORES,
    PREDIST,
)

ACC_NAMES = tuple(get_acc_names())
SCORES = ("acc_err", "winkler")

ARTEFACTS = (
    # main table: one tabular per accuracy measure
    # one tabular per accuracy measure and score (user's decision of 2026-11-27)
    *(
        Artefact("tables", f"tables/main/tabular/main_classic_{acc}_{score}.tex", MAIN)
        for acc in ACC_NAMES
        for score in SCORES
    ),
    # rank tables: one tabular per accuracy measure, AE above and W below (user's decision of 2026-11-28)
    *(Artefact("tables", f"tables/rank/tabular/main_classic_{acc}_rank.tex", RANK) for acc in ACC_NAMES),
    # tau chosen per pair on calibration bags (E5.3), compact table: one tabular per accuracy measure
    *(Artefact("tables", f"tables/tau_select/tabular/tau_select_compact_{acc}.tex", TAU_SELECT) for acc in ACC_NAMES),
    # coverage and amplitude: one tabular per accuracy measure (user's decision of 2026-11-25)
    *(
        Artefact(
            "tables",
            f"tables/coverage_amplitude/tabular/main_classic_{acc}_coverage_amplitude.tex",
            COVERAGE_AMPLITUDE,
        )
        for acc in ACC_NAMES
    ),
    # the binary datasets only, vanilla accuracy only (AC and CBPE estimate no other measure)
    Artefact("tables", "tables/binary/tabular/binary_classic_vanilla_accuracy.tex", BINARY),
    # the SQS methods with PACC and with KDEy: one tabular per accuracy measure, AE and W side by side
    *(Artefact("tables", f"tables/sqs_kdey/tabular/sqs_kdey_classic_{acc}.tex", SQS_KDEY_TABLE) for acc in ACC_NAMES),
    # coverage vs amplitude: linear axes and axes zoomed on the nominal values (user's decision of 2026-11-25)
    Artefact("figures", "plots/main/amplitude_vs_coverage/classic_vanilla_accuracy", AVC, name="amplitude_vs_coverage"),
    Artefact(
        "figures",
        "plots/main/amplitude_vs_coverage/classic_vanilla_accuracy_zoom",
        AVC,
        name="amplitude_vs_coverage_zoom",
    ),
    # the same in one colour, #E45756 (user's decision of 2026-11-27)
    Artefact(
        "figures",
        "plots/main/amplitude_vs_coverage/classic_vanilla_accuracy_single",
        AVC,
        name="amplitude_vs_coverage_single",
    ),
    Artefact(
        "figures",
        "plots/main/amplitude_vs_coverage/classic_vanilla_accuracy_single_zoom",
        AVC,
        name="amplitude_vs_coverage_single_zoom",
    ),
    # the pooled shift profile with bars in place of the one by group of K (user's decision of 2026-11-25)
    Artefact("figures", "plots/main/shift_profile/shift_profile_pooled_classic_vanilla_accuracy", SHIFT_PROFILE),
    *(
        Artefact(
            "figures",
            f"plots/binform_side_prior/binform_side_prior_pair_violins_{position}_all_vanilla_accuracy",
            BINFORM_SIDE_PRIOR,
        )
        for position in ("edge", "centre")
    ),
    # with KDEy since 2026-11-29 (PQ-KDEy-rho*, under kdey/)
    Artefact("figures", "plots/pq_rho/kdey/pq_rho_ae_w_vanilla_accuracy", PQ_RHO),
    Artefact("figures", "plots/target_size/u_scores/target_size_u-scores", TARGET_SIZE_SCORES),
    Artefact("figures", "plots/target_size/v_scores/target_size_v-scores", TARGET_SIZE_SCORES),
    # the training and average test times of E4.4 since 2026-11-28 (user's decision), drawn by the same command: one
    # figure (training time across |V|, average test time across |U|), in place of u-times and v-times
    Artefact("figures", "plots/target_size/times/target_size_times", TARGET_SIZE_SCORES),
    # E6.1: three test bags, one panel per distance (user's decision of 2026-11-28), with LR on vanilla accuracy: the
    # centre (academic-success), a vertex (page_block) and a random point where the quantifier misses (page_block)
    *(
        Artefact(
            "figures",
            f"plots/predist/{dataset}/vanilla_accuracy_LR_{PREDIST_METHOD}_{sample:02d}",
            PREDIST,
            name=f"predist_{region}_{dataset}_LR_{sample:02d}",
        )
        for region, dataset, sample in (
            ("centre", "academic-success", 0),
            ("vertex", "page_block", 1),
            ("random", "page_block", 4),
        )
    ),
)


def item_name(command: Command) -> str:
    """The name of the item of ``command``: its ``make`` target with ``tables-`` shortened to ``table-``."""
    return "table-" + command.target.removeprefix("tables-") if command.target.startswith("tables-") else command.target


# one item per command: name -> (command, its artefacts), in the order of COMMANDS
ITEMS = {item_name(command): (command, tuple(a for a in ARTEFACTS if a.command == command)) for command in COMMANDS}


def with_prerequisites(commands) -> list[Command]:
    """``commands``, each preceded by the commands of ``PREREQUISITES`` it needs (once each)."""
    return list(dict.fromkeys(c for command in commands for c in (*PREREQUISITES.get(command, ()), command)))


def generate(commands=COMMANDS) -> None:
    for command in with_prerequisites(commands):
        print(f"paper: {command.make()}", flush=True)
        subprocess.run(command.argv(), check=True)


KINDS = ("tables", "figures")


def kind_selection(kind: str) -> tuple[tuple[Command, ...], tuple[Artefact, ...]]:
    """The commands and the artefacts of one kind (``--kind``, user's request of 2026-11-28): the commands whose
    artefacts are all of ``kind``, in the order of ``COMMANDS`` (their prerequisites run before them anyway)."""
    commands = tuple(command for command, artefacts in ITEMS.values() if all(a.kind == kind for a in artefacts))
    return commands, tuple(a for a in ARTEFACTS if a.kind == kind)


def collect(
    root: str | None = None, artefacts=ARTEFACTS, clean: bool = True, kinds: tuple[str, ...] = KINDS
) -> list[str]:
    """Copy the artefacts into ``<root>/paper/`` (``root`` defaults to ``<OUT_DIR>/uncawe``); returns the copied
    destination paths. With ``clean`` the subfolders of ``kinds`` are emptied first (both for the full collection, one
    for ``--kind``); without it (one item, ``--only``) the other files of the paper folder are kept and those of
    ``artefacts`` overwritten."""
    root = root or env.root_dir
    pairs = [pair for artefact in artefacts for pair in artefact.files()]
    missing = [source for source, _ in pairs if not os.path.exists(os.path.join(root, source))]
    if missing:
        raise FileNotFoundError("Missing paper sources (generate them first):\n" + "\n".join(missing))

    paper_dir = os.path.join(root, PAPER_DIR)
    for kind in KINDS:
        if clean and kind in kinds:
            shutil.rmtree(os.path.join(paper_dir, kind), ignore_errors=True)
        os.makedirs(os.path.join(paper_dir, kind), exist_ok=True)
    copied = []
    for source, destination in pairs:
        shutil.copy2(os.path.join(root, source), os.path.join(root, destination))
        copied.append(destination)
    with open(os.path.join(paper_dir, "macros.tex"), "w") as f:
        f.write(METHOD_LATEX_PREAMBLE + "\n")
    return copied


def main(argv=None):
    parser = ArgumentParser(description="Regenerate and collect the tables and figures of the extended paper.")
    parser.add_argument("--generate", action="store_true", help="Run every command of the paper artefacts")
    parser.add_argument("--collect", action="store_true", help=f"Copy the artefacts into <OUT_DIR>/uncawe/{PAPER_DIR}/")
    parser.add_argument("--list", action="store_true", help="Print the commands and the artefacts")
    parser.add_argument(
        "--only", choices=list(ITEMS), default=None, help="One table or figure: its command and its artefacts only"
    )
    parser.add_argument(
        "--kind",
        choices=KINDS,
        default=None,
        help="Only the tables or only the figures: their commands, and only their subfolder emptied and collected",
    )
    args = parser.parse_args(argv)
    if not (args.generate or args.collect or args.list):
        parser.error("choose at least one of --generate, --collect, --list")
    if args.only is not None and args.kind is not None:
        parser.error("--only and --kind are alternatives")
    if args.only is not None:
        commands, artefacts = (ITEMS[args.only][0],), ITEMS[args.only][1]
    elif args.kind is not None:
        commands, artefacts = kind_selection(args.kind)
    else:
        commands, artefacts = COMMANDS, ARTEFACTS
    if args.list:
        for command in with_prerequisites(commands):
            print(command.make())
        for artefact in artefacts:
            for source, destination in artefact.files():
                print(f"{source} -> {destination}")
    if args.generate:
        generate(commands)
    if args.collect:
        kinds = KINDS if args.kind is None else (args.kind,)
        copied = collect(artefacts=artefacts, clean=args.only is None, kinds=kinds)
        print(f"paper: {len(copied)} files in {os.path.join(env.root_dir, PAPER_DIR)}")


if __name__ == "__main__":
    main()
