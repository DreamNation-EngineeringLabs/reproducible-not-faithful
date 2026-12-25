#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

test_count="$(find witnesses -maxdepth 2 -name test_witness.py | wc -l | tr -d ' ')"
if [ "$test_count" -ne 20 ]; then
  echo "ERROR: Expected 20 witness test files, found $test_count" >&2
  exit 1
fi

if [ "${UPDATE_WITNESS_JSON:-0}" != "1" ]; then
  json_count="$(find witnesses -maxdepth 2 -name witness_output.json | wc -l | tr -d ' ')"
  if [ "$json_count" -ne 20 ]; then
    echo "ERROR: Expected 20 witness_output.json files, found $json_count" >&2
    exit 1
  fi
fi

if [ "${UPDATE_COUNTERFACTUALS:-0}" != "1" ] && [ ! -f counterfactuals/summary.json ]; then
  echo "ERROR: Missing counterfactuals/summary.json" >&2
  exit 1
fi

START_TS="$(python3 -c 'import time; print(time.monotonic())')"
pytest witnesses/ counterfactuals/ adjudication/test_adjudication_tooling.py -v --tb=short
END_TS="$(python3 -c 'import time; print(time.monotonic())')"

python3 -c "print(f'Verified 20/20 deterministic CPU witness suites, the CPU counterfactuals (C-10, C-11, C-13), and the adjudication tests in {$END_TS - $START_TS:.2f} s')"
