# Reproduction targets. Run from the repository root.  PY=python3 by default.
PY ?= python3
RERUN ?= results/rerun

.PHONY: help install test test-all selftest analysis analysis-fast tables figures \
        experiments-cost experiments-attacks experiments-utility rerun-tables clean

help:
	@echo "make install              install core and test requirements"
	@echo "make test                 test suite without the two slow reproduction tests (1-2 min)"
	@echo "make test-all             full test suite incl. Table 3 and the projection Monte Carlo (~6 min)"
	@echo "make analysis-fast        Tables 2-11, Figures 1-3, all text numbers; Table 5/Fig. 2 from records (~1 min)"
	@echo "make analysis             same, re-running the projection Monte Carlo (~6 min)"
	@echo "make experiments-cost     E1 + E2 (Tables 7, 8), writes $(RERUN)/"
	@echo "make experiments-attacks  E4 (Table 10), writes $(RERUN)/"
	@echo "make experiments-utility  E5 (Table 11) on a GPU, writes $(RERUN)/"
	@echo "make rerun-tables         Tables 7-11 from $(RERUN)/ into output/rerun/"

install:
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest -m "not slow"

test-all:
	$(PY) -m pytest

selftest:
	$(PY) -m vdpfl.experiments selftest

analysis:
	$(PY) -m analysis

analysis-fast:
	$(PY) -m analysis --fast

tables:
	$(PY) -m analysis.tables_experiments

figures:
	$(PY) -m analysis.figures

experiments-cost:
	$(PY) -m vdpfl.experiments sysinfo --out $(RERUN)
	$(PY) -m vdpfl.experiments e1 --d 1970 46826 122890 1000000 --reps 3 --out $(RERUN)
	$(PY) -m vdpfl.experiments e2 --d 46826 --reps 3 --out $(RERUN)

experiments-attacks:
	$(PY) -m vdpfl.experiments e4 --d 1970 --trials 1000 --out $(RERUN)

experiments-utility:
	$(PY) -m vdpfl.fl_utility --dataset fmnist --device cuda --out $(RERUN)
	$(PY) -m vdpfl.fl_utility --dataset cifar10 --device cuda --client-chunk 250 --out $(RERUN)
	$(PY) -m vdpfl.fl_utility --validate-noise --out $(RERUN)

rerun-tables:
	$(PY) -m analysis.tables_experiments --results $(RERUN)

clean:
	rm -rf output/rerun .pytest_cache vdpfl/native/libvdnative.so vdpfl/native/libvdnative.dylib
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
