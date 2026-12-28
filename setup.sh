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
pip install polars duckdb pyarrow numpy scipy scikit-learn lightgbm lifelines mapie pytest matplotlib streamlit pyyaml

echo ""
echo "=== Setup complete ==="
echo "Next steps:"
echo "1. Place accepted_2007_to_2018Q4.csv.gz into data/raw/"
echo "2. Run: source .venv/bin/activate"
echo "3. Open your AI coding agent and paste KICKOFF_PROMPT.txt"
