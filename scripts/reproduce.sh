#!/usr/bin/env bash
# Everything from the cached data: build, test, recompute every stored number, redraw the figures and the README.
#
#   docker build -t volsurf-dev . && docker run --rm --cpus 8 --memory 8g -v "$PWD:/work" volsurf-dev scripts/reproduce.sh
#
# Without a cache it first downloads the trades from Deribit's public history server (hours, about 400 MB).
set -euo pipefail
cd "$(dirname "$0")/.."
build=${BUILD_DIR:-/tmp/volsurf-build}

cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure -j"$(nproc)" | tail -4
PYTHONPATH=python python -m pytest -q

if [ ! -f data/processed/holdout/2026-12-26.parquet ]; then
  for part in options futures dvol; do
    python scripts/download.py "$part" --start 2024-11-20 --end 2026-12-26
  done
  python scripts/prepare.py
fi
python scripts/run_study.py reproduce
python scripts/baselines.py
python scripts/diagnostics.py >/dev/null
python scripts/heston.py >/dev/null
python scripts/report.py
git -c safe.directory='*' diff --stat -- README.md FACTS.md docs results
echo "done: any file listed above differs from the committed one"
