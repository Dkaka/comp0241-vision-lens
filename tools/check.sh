#!/bin/sh
# Syntax-check every JS module (as an ES module, via stdin), then run all unit tests.
# Usage, from anywhere:  sh tools/check.sh
cd "$(dirname "$0")/.." || exit 1
status=0
for f in js/*.js js/techniques/*.js js/cpu/*.js js/icp/*.js js/xr/*.js tools/*.mjs; do
  if ! node --input-type=module --check < "$f"; then
    echo "syntax error in $f"; status=1
  fi
done
[ $status -eq 0 ] && echo "syntax ok"
for t in tools/test.mjs tools/test_stills.mjs tools/test_sift.mjs tools/test_icp.mjs tools/test_xr.mjs; do
  echo "== $t"
  node "$t" || { echo "FAILED: $t"; status=1; }
done
[ $status -eq 0 ] && echo "all checks passed"
exit $status
