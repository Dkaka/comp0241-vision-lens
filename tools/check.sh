#!/bin/sh
# Syntax-check every JS module (as an ES module, via stdin), then run the unit tests.
# Usage, from anywhere:  sh tools/check.sh
cd "$(dirname "$0")/.." || exit 1
status=0
for f in js/*.js js/techniques/*.js tools/*.mjs; do
  if ! node --input-type=module --check < "$f"; then
    echo "syntax error in $f"; status=1
  fi
done
[ $status -eq 0 ] && echo "syntax ok"
node tools/test.mjs || status=1
exit $status
