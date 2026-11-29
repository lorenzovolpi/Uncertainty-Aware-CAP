# Run UNCAWE experiments on the remote GPU server (default) or on this machine (WHERE=local).
#
# Typical workflow:
#   make init                 # once: create REMOTE_DIR and copy env.json, results, ... from OLD_DIR
#   make setup                # push the code and install the environment with uv
#   make run-main-classic     # start an experiment in a detached tmux session (ATTACH=1 to attach to it)
#   make status / make logs EXP=main-classic / make attach EXP=main-classic
#   make explog EXP=main      # experiment log <OUT_DIR>/<experiment>.log (FOLLOW=1 to keep reading)
#   make pull                 # copy tables and plots back to ./output
#   make test                 # run the unit tests on this machine, in the foreground
#
# Local runs: `make fetch-data` once (pretrain files and datasets from REMOTE), then
#   make run-binform WHERE=local JAX=cpu
# and `make push-results` / `make pull-results` to merge result files between the two machines.
#
# Every variable can be overridden on the command line, e.g. `make run-predist GPU=2 ARGS="--datasets letter"`.

WHERE      ?= remote
REMOTE     ?= bcuda
REMOTE_DIR ?= /home/volpi/uncawe-devel
OLD_DIR    ?= /home/volpi/uncawe
REMOTE_UV  ?= /home/volpi/miniconda3/bin/uv
# Interpreter of the remote environment: the stored results were produced with this Python (3.12.11); bcuda's
# /usr/bin/python3 (3.14) has no development headers, so dependencies without 3.14 wheels (quadprog) fail to build.
REMOTE_PY  ?= /home/volpi/miniconda3/bin/python3
GPU        ?= 0
JAX        ?= cpu
ARGS       ?=
LOCAL_OUT  ?= ./output
PULL_DIRS  ?= tables plots
LOG_LINES  ?= 300
FOLLOW     ?=
RESULTS    ?= main binform binform_e51 binform_e54 binform_e55 predist eb_binary main_e52_check target_size tau_select ctt

# Files and directories of OLD_DIR worth keeping in REMOTE_DIR (never overwritten if already present).
OLD_FILES  ?= env.json sorted_sets.json output

# Code pushed to REMOTE_DIR. Directories are mirrored (--delete), so stale modules do not survive.
PUSH_DIRS  := src scripts tests
PUSH_FILES := pyproject.toml uv.lock README.md

# Where `fetch-data` puts pretrain files and datasets (the defaults of cap.env on this machine).
LOCAL_CAP_DATA ?= $(HOME)/cap_data
LOCAL_DATA_ROOT ?= $(HOME)

# Experiments: run-<name> runs `uv run <command> $(ARGS)`.
# Table targets carry no mode flag: pass it in ARGS (--tables, --pdf or --all), e.g. `make run-tables-main ARGS=--tables`.
EXP_pretrain-classic := python -m uncawe.pretrain.classic
EXP_pretrain-classic-binary := python -m uncawe.pretrain.classic_binary
EXP_main-classic     := python -m uncawe.main --classic
EXP_binform          := python -m uncawe.binform
EXP_binform-e51      := python -m uncawe.binform --e51
# E5.4: --datasets connect-4 poker_hand letter in ARGS for the pilot
EXP_binform-e54      := python -m uncawe.binform --e54
# E5.5: --datasets connect-4 poker_hand letter in ARGS for the pilot
EXP_binform-e55      := python -m uncawe.binform --e55
EXP_predist          := python -m uncawe.predist
EXP_eb-binary        := python -m uncawe.experiments.eb_binary
EXP_tempering-check  := python -m uncawe.experiments.tempering_check
# the study target_size (E4.2): pass --run (or --counts, the class counts of the subsamples of V only) in ARGS
EXP_target-size      := python -m uncawe.experiments.target_size
# E4.4a and E4.4b (WP-28): the six methods, the datasets of main, LR; --datasets in ARGS restricts them (the pilot);
# target-size-e44b-counts writes the class counts of the levels of E4.4b (v_counts_e44b.csv), without running a method
EXP_target-size-e44a := python -m uncawe.experiments.target_size --run --e44a
EXP_target-size-e44b := python -m uncawe.experiments.target_size --run --e44b
EXP_target-size-e44b-counts := python -m uncawe.experiments.target_size --counts --e44b
# the study tau_select (E5.3): --pilot for the pilot datasets, no ARGS for the full run
EXP_tau-select       := python -m uncawe.experiments.tau_select
# the gate of the solver of E7.2a (WP-26): EM against QuaPy's KDEyML on the pilot pairs, selection only
EXP_kdey-cal-solver  := python -m uncawe.experiments.kdey_cal_solver
# E8.2 (WP-30): --pilot in ARGS for the pilot (mammographic, poker_hand, letter with LR), no ARGS for the full run
EXP_ctt              := python -m uncawe.experiments.ctt
EXP_tables-main      := python -m uncawe.tables.main --classic
EXP_tables-rank      := python -m uncawe.tables.rank --classic
EXP_tables-coverage-amplitude := python -m uncawe.tables.coverage_amplitude --classic
EXP_tables-binform   := python -m uncawe.tables.binform
EXP_tables-binform-prior := python -m uncawe.tables.binform_prior
EXP_tables-binform-centre-edge := python -m uncawe.tables.binform_centre_edge
EXP_tables-binform-side-prior := python -m uncawe.tables.binform_side_prior
EXP_tables-estimand-gap := python -m uncawe.tables.estimand_gap
EXP_tables-displacement := python -m uncawe.tables.displacement
EXP_tables-pushforward := python -m uncawe.tables.pushforward
EXP_tables-eb-prior  := python -m uncawe.tables.eb_prior
EXP_tables-eb-binary := python -m uncawe.tables.eb_binary
EXP_tables-hierarchical := python -m uncawe.tables.hierarchical
EXP_tables-baycap-h  := python -m uncawe.tables.baycap_h
EXP_tables-baycap-hf := python -m uncawe.tables.baycap_hf
EXP_tables-baycap-hfn := python -m uncawe.tables.baycap_hfn
EXP_tables-baycap-fixed := python -m uncawe.tables.baycap_fixed
EXP_tables-baycap-kdey-hf := python -m uncawe.tables.baycap_kdey_hf
EXP_tables-error-split := python -m uncawe.tables.error_split
EXP_tables-predist   := python -m uncawe.tables.predist
EXP_tables-pq-rho    := python -m uncawe.tables.pq_rho
EXP_tables-sqs-b     := python -m uncawe.tables.sqs_b
EXP_tables-baycap-kdey-inst := python -m uncawe.tables.baycap_kdey_inst
EXP_tables-baycap-kdey-cb := python -m uncawe.tables.baycap_kdey_cb
EXP_tables-tempering := python -m uncawe.tables.tempering
EXP_tables-target-size := python -m uncawe.tables.target_size
EXP_tables-target-size-scores := python -m uncawe.tables.target_size_scores
EXP_tables-tau-select := python -m uncawe.tables.tau_select
EXP_tables-kdey-loo  := python -m uncawe.tables.kdey_loo
EXP_tables-kdey-cal  := python -m uncawe.tables.kdey_cal
EXP_tables-kdey-cal-solver := python -m uncawe.tables.kdey_cal_solver
EXP_tables-kdey-tcal := python -m uncawe.tables.kdey_tcal
EXP_tables-average-confidence := python -m uncawe.tables.average_confidence
EXP_tables-ctt       := python -m uncawe.tables.ctt
EXP_tables-ac-lsb    := python -m uncawe.tables.ac_lsb
EXP_tables-ac-cbpe   := python -m uncawe.tables.ac_cbpe --classic
# main-style table on the binary datasets: DoC, QuAcc, LEAP, AC, CBPE, BayCAP-KDEy (paper set; ARGS="--tables --no-std")
EXP_tables-binary    := python -m uncawe.tables.binary --classic
# the SQS methods with PACC and with KDEy, pair by pair (WP-36; paper set; ARGS="--tables --no-std")
EXP_tables-sqs-kdey  := python -m uncawe.tables.sqs_kdey --classic
EXP_plot-avc         := python -m uncawe.plots.amplitude_vs_coverage --domain classic
EXP_plot-aew         := python -m uncawe.plots.ae_vs_winkler --domain classic
EXP_plot-rank        := python -m uncawe.plots.rank_heatmap --domain classic
EXP_plot-binform     := python -m uncawe.plots.binform_simplex
EXP_plot-binform-prior := python -m uncawe.plots.binform_prior
EXP_plot-binform-centre-edge := python -m uncawe.plots.binform_centre_edge
EXP_plot-binform-side-prior := python -m uncawe.plots.binform_side_prior
EXP_plot-displacement := python -m uncawe.plots.displacement
EXP_plot-pushforward := python -m uncawe.plots.pushforward
EXP_plot-eb-prior    := python -m uncawe.plots.eb_prior
EXP_plot-eb-binary   := python -m uncawe.plots.eb_binary
EXP_plot-hierarchical := python -m uncawe.plots.hierarchical
EXP_plot-baycap-h    := python -m uncawe.plots.baycap_h
EXP_plot-baycap-hf   := python -m uncawe.plots.baycap_hf
EXP_plot-baycap-hfn  := python -m uncawe.plots.baycap_hfn
EXP_plot-baycap-fixed := python -m uncawe.plots.baycap_fixed
EXP_plot-baycap-kdey-hf := python -m uncawe.plots.baycap_kdey_hf
EXP_plot-error-split := python -m uncawe.plots.error_split
EXP_plot-pq-rho      := python -m uncawe.plots.pq_rho
EXP_plot-sqs-b       := python -m uncawe.plots.sqs_b
EXP_plot-baycap-kdey-inst := python -m uncawe.plots.baycap_kdey_inst
EXP_plot-baycap-kdey-cb := python -m uncawe.plots.baycap_kdey_cb
EXP_plot-tempering   := python -m uncawe.plots.tempering
EXP_plot-target-size := python -m uncawe.plots.target_size
# E4.4: --without poker_hand in ARGS for the check of E4.4b
EXP_plot-target-size-scores := python -m uncawe.plots.target_size_scores
EXP_plot-tau-select  := python -m uncawe.plots.tau_select
EXP_plot-kdey-loo    := python -m uncawe.plots.kdey_loo
EXP_plot-kdey-cal    := python -m uncawe.plots.kdey_cal
EXP_plot-kdey-tcal   := python -m uncawe.plots.kdey_tcal
EXP_plot-ctt         := python -m uncawe.plots.ctt
EXP_plot-ac-lsb      := python -m uncawe.plots.ac_lsb
EXP_plot-shift-profile := python -m uncawe.plots.shift_profile --domain classic
# E6.1: redraw test bags of predist from the stored results (--samples dataset/classifier/sample_id; default the three
# of the paper), pdf and png under <OUT_DIR>/uncawe/plots/predist/<dataset>/
EXP_plot-predist     := python -m uncawe.plots.predist
# every table and figure of the extended paper, regenerated and collected in <OUT_DIR>/uncawe/paper/ (docs/paper.md);
# then make pull PULL_DIRS=paper
EXP_paper            := python -m uncawe.paper --generate --collect
# only the tables, or only the figures, of the paper (--kind): their commands, then only that subfolder of
# <OUT_DIR>/uncawe/paper/ emptied and collected again (the other kept); then make pull PULL_DIRS=paper
EXP_paper-tables     := python -m uncawe.paper --generate --collect --kind tables
EXP_paper-plots      := python -m uncawe.paper --generate --collect --kind figures
# one table or figure of the paper at a time (src/uncawe/paper.py:ITEMS): its command, then only its artefacts copied
# into <OUT_DIR>/uncawe/paper/ (the others kept); then make pull PULL_DIRS=paper
EXP_paper-table-main := python -m uncawe.paper --generate --collect --only table-main
EXP_paper-table-rank := python -m uncawe.paper --generate --collect --only table-rank
EXP_paper-table-tau-select := python -m uncawe.paper --generate --collect --only table-tau-select
EXP_paper-table-coverage-amplitude := python -m uncawe.paper --generate --collect --only table-coverage-amplitude
EXP_paper-table-binary := python -m uncawe.paper --generate --collect --only table-binary
EXP_paper-table-sqs-kdey := python -m uncawe.paper --generate --collect --only table-sqs-kdey
EXP_paper-plot-avc   := python -m uncawe.paper --generate --collect --only plot-avc
EXP_paper-plot-shift-profile := python -m uncawe.paper --generate --collect --only plot-shift-profile
EXP_paper-plot-binform-side-prior := python -m uncawe.paper --generate --collect --only plot-binform-side-prior
EXP_paper-plot-pq-rho := python -m uncawe.paper --generate --collect --only plot-pq-rho
EXP_paper-plot-target-size-scores := python -m uncawe.paper --generate --collect --only plot-target-size-scores
EXP_paper-plot-predist := python -m uncawe.paper --generate --collect --only plot-predist
EXP_test             := python -m unittest discover -s tests
# toy of Ext. 3/5: where tau acts in BayCAP-KDEy-h-inst and the selection of E5.3 (--reps, --jobs in ARGS)
EXP_toy-tau-placement := python scripts/toys/ext5_tau_placement.py
# the same for BayesCAP-real and BayesCAP-Hf-real
EXP_toy-tau-placement-baycap := python scripts/toys/ext5_tau_placement_baycap.py
EXP_bench-bayes-jobs := python scripts/bench/bayes_n_jobs.py
EXP_bench-xla-stored := python scripts/bench/xla_vs_stored.py

EXPERIMENTS := $(patsubst EXP_%,%,$(filter EXP_%,$(.VARIABLES)))

RSYNC := rsync -az --exclude __pycache__ --exclude '*.egg-info' --exclude .venv
SSH   := ssh $(REMOTE)

# Where commands run: ON runs a quoted shell command, DIR is the project folder, UV the uv binary.
ifeq ($(WHERE),local)
  ON       := bash -c
  ON_TTY   := bash -c
  DIR      := $(CURDIR)
  UV       := uv
  RUN_DEPS :=
else ifeq ($(WHERE),remote)
  ON       := $(SSH)
  ON_TTY   := ssh -t $(REMOTE)
  DIR      := $(REMOTE_DIR)
  UV       := UV_PYTHON=$(REMOTE_PY) $(REMOTE_UV)
  RUN_DEPS := push
else
  $(error WHERE must be 'local' or 'remote', got '$(WHERE)')
endif

# Header of every run log: code revision (computed here, so it matches what `push` just sent) and settings.
REV_COMMIT   := $(shell git rev-parse HEAD)
REV_DESCRIBE := $(shell git describe --always --dirty)
JAX_ENV      := $(if $(JAX),JAX_PLATFORMS=$(JAX))

.PHONY: help list init push setup run-% status logs explog attach stop pull fetch-data pull-results push-results test

help:
	@sed -n '2,16p' $(firstword $(MAKEFILE_LIST)) | sed 's/^# \{0,1\}//'
	@echo "Experiments (make run-<name>):"
	@$(foreach e,$(sort $(EXPERIMENTS)),printf '  %-18s %s\n' '$(e)' '$(EXP_$(e))';)

list:
	@echo $(sort $(EXPERIMENTS))

## One-time initialisation: copy useful files from the old folder (remote-to-remote, no overwrite).
init:
	$(SSH) 'set -e; mkdir -p $(REMOTE_DIR); cd $(OLD_DIR); \
	  rsync -a --ignore-existing --exclude .Trash-1000 $(OLD_FILES) $(REMOTE_DIR)/; \
	  ls -la $(REMOTE_DIR)'

## Push the working tree (including uncommitted changes).
push:
	$(SSH) 'mkdir -p $(REMOTE_DIR)'
	$(RSYNC) --delete $(PUSH_DIRS) $(REMOTE):$(REMOTE_DIR)/
	$(RSYNC) $(PUSH_FILES) $(REMOTE):$(REMOTE_DIR)/

## Install the environment pinned by uv.lock (pushing first when remote).
setup: $(RUN_DEPS)
	$(ON) 'cd $(DIR) && $(UV) sync --locked'

## Start an experiment in a detached tmux session named uncawe-<name>; output goes to <OUT_DIR>/runs/.
## ATTACH=1 attaches the terminal to the session once it has started (detach with C-b d; the run goes on).
run-%: $(RUN_DEPS)
	@test -n '$(EXP_$*)' || { echo "Unknown experiment '$*'. Known: $(sort $(EXPERIMENTS))"; exit 1; }
	$(ON) 'cd $(DIR) && mkdir -p output/runs && \
	  if tmux has-session -t uncawe-$* 2>/dev/null; then echo "uncawe-$* is already running"; exit 1; fi; \
	  log=output/runs/$*_$$(date +%Y%m%d-%H%M%S).out; ln -sfn $$(basename $$log) output/runs/$*.latest; \
	  printf "%s\n" "commit: $(REV_COMMIT)" "describe: $(REV_DESCRIBE)" "host: $$(hostname)" \
	    "cmd: $(EXP_$*) $(ARGS)" "gpu: $(GPU)" "jax: $(or $(JAX),default)" "start: $$(date -Iseconds)" > $$log; \
	  tmux new-session -d -s uncawe-$* "set -o pipefail; \
	    CUDA_VISIBLE_DEVICES=$(GPU) $(JAX_ENV) $(UV) run --locked $(EXP_$*) $(ARGS) 2>&1 | tee -a $$log; \
	    echo \"exit: \$$? end: \$$(date -Iseconds)\" >> $$log" && echo "started uncawe-$* ($(WHERE)), log: $(DIR)/$$log"'
	$(if $(ATTACH),$(ON_TTY) 'tmux attach -t uncawe-$* 2>/dev/null || echo "uncawe-$* has already ended: see make logs EXP=$*"')

status:
	@$(ON) 'tmux ls 2>/dev/null | grep "^uncawe-" || echo "no uncawe sessions"; \
	  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv'

logs:
	@test -n '$(EXP)' || { echo "usage: make logs EXP=<name> [WHERE=local]"; exit 1; }
	@$(ON) 'tail -n 50 $(DIR)/output/runs/$(EXP).latest'

## Tail the experiment log <OUT_DIR>/<EXP>.log written by the code (EXP is the experiment: main, binform, predist,
## eb_binary, pretrain.classic, pretrain.classic_binary), with OUT_DIR resolved as the code does (env.json entry of the host, else the cap.env default).
explog:
	@test -n '$(EXP)' || { echo "usage: make explog EXP=<main|binform|predist|eb_binary|pretrain.classic|pretrain.classic_binary> [FOLLOW=1] [LOG_LINES=n] [WHERE=local]"; exit 1; }
	@$(ON) 'cd $(DIR) && out=$$($(UV) run --locked python -c "import os, uncawe.env as e; print(os.path.dirname(e.root_dir))" 2>/dev/null | tail -n 1) && \
	  echo "==> $$out/$(EXP).log" && tail -n $(LOG_LINES) $(if $(FOLLOW),-f) "$$out/$(EXP).log"'

attach:
	@test -n '$(EXP)' || { echo "usage: make attach EXP=<name> [WHERE=local]"; exit 1; }
	$(ON_TTY) 'tmux attach -t uncawe-$(EXP)'

stop:
	@test -n '$(EXP)' || { echo "usage: make stop EXP=<name> [WHERE=local]"; exit 1; }
	$(ON) 'tmux kill-session -t uncawe-$(EXP)'

## Copy generated tables and plots back (not the raw parquet results).
pull:
	mkdir -p $(LOCAL_OUT)/uncawe
	$(foreach d,$(PULL_DIRS),rsync -az $(REMOTE):$(REMOTE_DIR)/output/uncawe/$(d) $(LOCAL_OUT)/uncawe/;)

## Copy pretrain files and datasets from REMOTE so that local runs find them (no overwrite).
fetch-data:
	mkdir -p $(LOCAL_CAP_DATA) $(LOCAL_DATA_ROOT)
	rsync -az --ignore-existing $(REMOTE):/home/volpi/cap_data/pretrain $(LOCAL_CAP_DATA)/
	rsync -az --ignore-existing $(REMOTE):/home/volpi/quapy_data $(REMOTE):/home/volpi/scikit_learn_data $(LOCAL_DATA_ROOT)/

## Merge result files of the experiments in RESULTS. Result files are written once per cell, so
## --ignore-existing never replaces a result: a cell computed on both machines keeps the receiver's copy.
pull-results:
	mkdir -p $(LOCAL_OUT)/uncawe
	$(foreach r,$(RESULTS),rsync -az --ignore-existing $(REMOTE):$(REMOTE_DIR)/output/uncawe/$(r) $(LOCAL_OUT)/uncawe/;)

push-results:
	$(foreach r,$(RESULTS),test ! -d $(LOCAL_OUT)/uncawe/$(r) || rsync -az --ignore-existing $(LOCAL_OUT)/uncawe/$(r) $(REMOTE):$(REMOTE_DIR)/output/uncawe/;)

## Run the unit tests on this machine, in the foreground (ARGS are passed to unittest, e.g. ARGS=-v).
test:
	uv run --locked python -m unittest discover -s tests $(ARGS)
