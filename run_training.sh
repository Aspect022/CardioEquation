#!/usr/bin/env bash
# Kept for backwards compatibility — the pipeline now lives in run_all.sh.
#   ./run_training.sh            == bash run_all.sh full
#   ./run_training.sh pilot      == bash run_all.sh pilot
#   ./run_training.sh smoke      == bash run_all.sh smoke
exec bash "$(dirname "$(readlink -f "$0")")/run_all.sh" "$@"
