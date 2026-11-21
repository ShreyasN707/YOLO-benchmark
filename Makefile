##
## Makefile — one-command reproduction
## Usage: make all  OR  make phase0, phase1, ... individually
## Requires: conda env ML activated, or run via `conda run -n ML make <target>`
##

PYTHON := conda run -n ML python
CONFIG  := configs/base.yaml

.PHONY: all phase0 phase1 phase2 phase3 phase4 phase5 test clean

all: phase0 phase1 phase2 phase3 phase4

phase0:
	$(PYTHON) scripts/prepare_data.py   --config $(CONFIG)
	$(PYTHON) scripts/dataset_summary.py --config $(CONFIG)

phase1:
	$(PYTHON) scripts/train_baseline.py  --config $(CONFIG)

phase2:
	$(PYTHON) scripts/run_loss_sweep.py  --config $(CONFIG)
	$(PYTHON) scripts/plot_loss_results.py --config $(CONFIG)

phase3:
	$(PYTHON) scripts/export_benchmark.py --config $(CONFIG)

phase4:
	$(PYTHON) scripts/error_analysis.py  --config $(CONFIG)
	$(PYTHON) scripts/gradcam_vis.py     --config $(CONFIG)

phase5:
	$(PYTHON) scripts/phase5_oa_grade.py --config configs/phase5.yaml

test:
	$(PYTHON) -m unittest tests/test_losses.py

clean:
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true
