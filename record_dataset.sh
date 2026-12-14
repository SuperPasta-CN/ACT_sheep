#!/usr/bin/env bash
# Optional wrapper for an external lab recorder. It requires attached hardware.
set -euo pipefail
: "${SO101_LAB_SCRIPTS:?Set SO101_LAB_SCRIPTS to the external lab scripts directory}"
exec python "$SO101_LAB_SCRIPTS/record_dataset.py" "$@"
