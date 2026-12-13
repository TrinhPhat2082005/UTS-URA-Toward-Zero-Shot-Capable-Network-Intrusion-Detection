#!/usr/bin/env bash
# Reference sets and novelty scores of all 63 cells. Finished cells are skipped.
#   bash run_all.sh [python]
set -eu
cd "$(dirname "$0")"
PY=${1:-python}
OUT=${ZETA_OUT:-../../../results}
for SEED in 0 1 2; do
  for SET in B1 B2 B3; do
    for CAMPAIGN in P1_http_flood Slowloris LOIC-UDP SSH Web Bot Infiltration; do
      [ -f "$OUT/reference_sets/$SET/seed_$SEED/$CAMPAIGN/novelty_scores_S0.npz" ] && continue
      "$PY" build_reference_sets.py "$SET" "$SEED" "$CAMPAIGN"
    done
  done
done
