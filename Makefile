.PHONY: setup test reproduce app clean

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
STREAMLIT := .venv/bin/streamlit

setup:
	chmod +x setup.sh && ./setup.sh

test:
	$(PYTEST) -v tests/

reproduce:
	@echo "Wire full Phase 1-7 pipeline runner here during Phase 8."
	$(PYTEST) -v tests/

app:
	$(STREAMLIT) run app/simulator.py

clean:
	rm -rf __pycache__ .pytest_cache src/**/__pycache__ tests/__pycache__
