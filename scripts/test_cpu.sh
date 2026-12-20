#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
for suite in allocation metrics svcca overlap; do
    python -m unittest discover -s tests -p "test_${suite}.py"
done
python examples/select_layers.py
