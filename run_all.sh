#!/bin/bash
set -e

MAX=${1:-300}

echo "=== Phishing Screenshot Visual Clustering Pipeline ==="
echo "Max screenshots: $MAX"
echo ""

python collect.py --max "$MAX"
python embed.py
python cluster.py
python analyze.py

echo ""
echo "Done. Results in output/"
