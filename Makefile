.PHONY: setup test reproduce reproduce-fast app clean

ifeq ($(OS),Windows_NT)
PYTHON := .venv/Scripts/python.exe
PYTEST := .venv/Scripts/pytest.exe
STREAMLIT := .venv/Scripts/streamlit.exe
SETUP_CMD := python -m venv .venv && .venv/Scripts/python.exe -m pip install --upgrade pip && .venv/Scripts/pip.exe install -r requirements.txt
RM_CACHE := $(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; shutil.rmtree('.pytest_cache', ignore_errors=True)"
else
PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit
SETUP_CMD := python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/pip install -r requirements.txt
RM_CACHE := rm -rf __pycache__ .pytest_cache src/**/__pycache__ tests/__pycache__
endif

setup:
	$(SETUP_CMD)

test:
	$(PYTEST) -v tests/

reproduce:
	$(PYTHON) -m src.pipeline.run_all
	$(PYTEST) -v tests/

reproduce-fast:
	$(PYTHON) -m src.pipeline.run_all --skip-ingest
	$(PYTEST) -v tests/

app:
	$(STREAMLIT) run app/simulator.py

clean:
	$(RM_CACHE)
