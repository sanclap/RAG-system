#!/bin/bash
# Single-command runner: python run_all.py
# Builds index then runs evaluation
set -e
cd "$(dirname "$0")"
echo "=== Step 1: Ingest & Index ==="
python ingest.py
echo ""
echo "=== Step 2: Run Evaluation ==="
python evaluate.py
