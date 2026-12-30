# Set PYTHON to the interpreter with NumPy and SciPy. LES is an optional dependency.
PYTHON ?= python3
ASTRA ?= ../ASTRA-LES
RUNS ?= runs
PYTHONPATH := $(abspath $(ASTRA))/les:$(CURDIR):$(PYTHONPATH)
export PYTHONPATH
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: help check les check-les sample sample-les validation
help:
	@echo "make check | sample | check-les | sample-les | validation"
	@echo "Set PYTHON=.venv/bin/python and ASTRA=../ASTRA as needed."
check:
	$(PYTHON) -m pytest -q -m 'not astra'
les:
	$(MAKE) -C $(ASTRA) les
check-les: les
	$(PYTHON) -c 'import astra_les'
	$(PYTHON) -m pytest -q -m astra
sample:
	$(PYTHON) -m terra run cases/cantilever.json --out $(RUNS)/cantilever
	$(PYTHON) -m terra run cases/tube.json --out $(RUNS)/tube
	$(PYTHON) -m terra view $(RUNS)/cantilever $(RUNS)/tube --out $(RUNS)/sample.html
sample-les: les
	$(PYTHON) -m terra run cases/wing-small.json --out $(RUNS)/wing-small
	$(PYTHON) -m terra view $(RUNS)/wing-small --out $(RUNS)/wing-small.html
validation: les
	$(PYTHON) -m terra validate --agard --astra --out $(RUNS)/validation
