#!/usr/bin/env bash
# usage: ./run.sh register_a.csv register_b.csv matches.csv
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -ne 3 ]]; then echo "usage: $0 register_a.csv register_b.csv matches.csv" >&2; exit 2; fi
exec python3 "$HERE/reconcile.py" "$1" "$2" "$3" --model "$HERE/model.json"
