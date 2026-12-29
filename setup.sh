#!/usr/bin/env bash
set -euo pipefail

echo "=== Initializing temporal-credit-survival environment ==="

if [ ! -d ".git" ]; then
  git init
  echo "Initialized git repository."
fi

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "=== Setup complete ==="
echo "Next steps:"
echo "1. Place accepted_2007_to_2018Q4.csv.gz into data/raw/"
echo "2. Run: source .venv/bin/activate"
echo "3. Run: python -m src.pipeline.run_all && pytest -v"
echo "4. Launch app: streamlit run app/simulator.py"
