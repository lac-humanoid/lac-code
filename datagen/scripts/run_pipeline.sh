#!/bin/bash
# Generate a dataset in one go: generate -> check -> merge (with manifest).
#
#   bash datagen/scripts/run_pipeline.sh <robot> <force|couple> <library.npz> [<library.npz> ...]
#
# Settings (environment variables):
#   LAC_DATA      root of generated data; the dataset goes to $LAC_DATA/<robot>/dataset/<mode>,
#                 the per-shard files to $LAC_DATA/<robot>/dataset/<mode>_raw
#   WORKERS       processes to run at a time (default: number of CPU cores)
#   NUM_SHARDS    shards the library is split into (default: WORKERS)
#   SHARDS        shards to generate, as START:STOP[:STEP] and/or single ids, comma-separated
#                 (default: all NUM_SHARDS shards). To generate part of a library, split it into
#                 many shards and pick some that are spread out: NUM_SHARDS=11307 SHARDS=0:10000:10
#                 on a library of 565,350 entries gives 1000 shards of 50 entries
#   MAX_ENTRIES   stop every shard after this many entries (default 0 = all)
#   SEED          base random seed (default 0)
#
# Run it from the root of the repository, in the lac_datagen environment.
set -eo pipefail
if [ $# -lt 3 ]; then
  sed -n '2,18p' "$0"; exit 2
fi
ROBOT=$1; MODE=$2; shift 2
: "${LAC_DATA:?set LAC_DATA to the root directory for generated data}"
WORKERS=${WORKERS:-$(nproc)}
NUM_SHARDS=${NUM_SHARDS:-$WORKERS}
SHARDS=${SHARDS:-0:$NUM_SHARDS}
MAX_ENTRIES=${MAX_ENTRIES:-0}
SEED=${SEED:-0}
OUT="$LAC_DATA/$ROBOT/dataset/$MODE"
RAW="${OUT}_raw"
if [ -e "$OUT/manifest.npz" ]; then
  echo "$OUT already holds a merged dataset; move it away or use another LAC_DATA" >&2; exit 1
fi

# The solver is single-threaded; keep the linear-algebra libraries from starting more threads.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

echo "=== [1/3] generate: robot=$ROBOT mode=$MODE workers=$WORKERS shards=$SHARDS of $NUM_SHARDS -> $RAW ==="
python -m lac_datagen.generate --robot "$ROBOT" --mode "$MODE" --library "$@" \
  --out_dir "$RAW" --seed "$SEED" --max_entries "$MAX_ENTRIES" \
  --parallel_workers "$WORKERS" --total_shards "$NUM_SHARDS" --shards "$SHARDS"

echo "=== [2/3] check ==="
python -m lac_datagen.check --robot "$ROBOT" --mode "$MODE" --dir "$RAW"

echo "=== [3/3] merge -> $OUT ==="
python -m lac_datagen.merge --raw "$RAW" --out "$OUT" --quiet
echo "=== done: train with $OUT ==="
