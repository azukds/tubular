#!/usr/bin/env bash
# Run pytest, tolerating benchmarks that cannot be imported.
#
# Used when running the current tests against older code (e.g. the last release),
# where tests for new classes fail to import. Those tests are skipped with a
# notice; any other failure (a failing test, a non-import collection error) still
# fails the run.
#
# Usage: pytest_allow_import_errors.sh <pytest args>

set -uo pipefail

log="${RUNNER_TEMP:-/tmp}/pytest_allow_import_errors.log"

count_in_log() { grep -c -E "$1" "$log" || true; }

status=0
uv run --no-sync pytest --continue-on-collection-errors -rEf "$@" > "$log" 2>&1 || status=$?
cat "$log"

[ "$status" -eq 0 ] && exit 0

collection_errors=$(count_in_log '^_+ ERROR collecting ')
import_errors=$(count_in_log '^ImportError while importing test module')
test_failures=$(count_in_log '^(FAILED|ERROR) .*::')

# pytest exits 1 when tests fail or error, which includes collection errors
only_import_errors=false
if [ "$status" -eq 1 ] && [ "$collection_errors" -gt 0 ] \
   && [ "$collection_errors" -eq "$import_errors" ] && [ "$test_failures" -eq 0 ]; then
  only_import_errors=true
fi

if [ "$only_import_errors" = false ]; then
  echo "::error::pytest failed for reasons other than missing imports"
  exit 1
fi

grep -E '^ERROR ' "$log" | sort -u | while read -r _ file _; do
  echo "::notice::$file could not be imported, so it will not be compared"
done
