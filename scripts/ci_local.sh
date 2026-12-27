#!/usr/bin/env bash
# Runs the jobs of .github/workflows/ci.yml on this machine, each from a clean copy of the last commit.
#   docker run --rm -v "$PWD:/repo:ro" volsurf-dev bash /repo/scripts/ci_local.sh
set -uo pipefail
export UV_LINK_MODE=copy
git config --global --add safe.directory '*'
work=$(mktemp -d)
copy() { git clone -q /repo "$work/$1"; }
report() {
  if [ "$2" -eq 0 ]; then echo "PASS  $1"; else echo "FAIL  $1"; tail -40 "$work/$1.log"; touch "$work/failed"; fi
}
cpp_job() { # name, extra cmake flags
  copy "$1" && cd "$work/$1" &&
    cmake -S . -B build -G Ninja -DVOLSURF_BUILD_PYTHON=OFF "${@:2}" && cmake --build build -j3 &&
    ctest --test-dir build --output-on-failure -j4
}
python_job() { # name, python version
  copy "$1" && cd "$work/$1" && uv venv -q --python "$2" .venv && export VIRTUAL_ENV="$PWD/.venv" &&
    export PATH="$VIRTUAL_ENV/bin:$PATH" && uv pip install -q ".[dev]" && python -m pytest -q &&
    python scripts/report.py --check &&
    { [ "$2" != 3.11 ] || { ruff check python tests scripts && mypy; }; }
}
run() { # name, function, args
  ( "$2" "$1" "${@:3}" ) >"$work/$1.log" 2>&1
  report "$1" $?
}
# Two jobs at a time.
CC=gcc-13 CXX=g++-13 run gcc cpp_job -DCMAKE_BUILD_TYPE=Release &
CC=clang-18 CXX=clang++-18 run clang cpp_job -DCMAKE_BUILD_TYPE=Release &
wait
export CC=gcc-13 CXX=g++-13 UBSAN_OPTIONS=halt_on_error=1
run asan-ubsan cpp_job -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVOLSURF_SANITIZE=ON -DVOLSURF_BUILD_BENCH=OFF &
run tsan cpp_job -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVOLSURF_TSAN=ON -DVOLSURF_BUILD_BENCH=OFF &
wait
run python-3.11 python_job 3.11 &
run python-3.13 python_job 3.13 &
wait
status=0
[ ! -e "$work/failed" ] || status=1
echo "commit $(git -C /repo rev-parse --short HEAD) exit $status"
exit $status
