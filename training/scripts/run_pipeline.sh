#!/usr/bin/env bash
# LAC training pipeline: train -> adapt (-> finetune), one fresh process per phase.
#
# Each phase is launched as its own process that loads the final checkpoint of the previous
# phase. Starting a new process per phase gives every phase a clean simulator and GPU memory.
# With more than one GPU the phase is launched with torchrun, one rank per GPU.
#
# Usage (inside the Isaac Lab python environment, with LAC_DATA set):
#
#   bash run_pipeline.sh                                  # paper setting: 20000 + 10000 iterations
#   NUM_ENVS=4096 TRAIN_ITERS=2000 ADAPT_ITERS=1000 bash run_pipeline.sh
#
# Settings (environment variables):
#   TASK            task id                                   (default LAC-G1-23dof-v0)
#   NUM_ENVS        environments PER GPU                      (default 8192)
#   TRAIN_ITERS     iterations of the train phase             (default 20000)
#   ADAPT_ITERS     iterations of the adapt phase             (default 10000; 0 = stop after train)
#   FINETUNE_ITERS  iterations of the finetune phase          (default 0 = skip)
#   NPROC           number of GPUs                            (default: all GPUs nvidia-smi lists)
#   LAC_GPU_OFFSET  index of the first GPU to use             (default 0; with one GPU, the GPU to use)
#   LOG_ROOT        where run directories are created         (default <repo>/training/logs)
#   SAVE_INTERVAL   iterations between checkpoints            (default 500)
#   FILE_CACHE      trajectory files kept in host memory per GPU (default 120; memory only, see README)
#   BACKUP_DIR      copy the finished run directory here      (default: none)
#
# Multi-GPU note: no seed is passed, on purpose. Every rank then seeds its trajectory sampler
# from OS entropy and the ranks see different trajectories; a shared seed would make all ranks
# sample the same files.
#
# Resuming: point RESUME_BASE at an existing run directory and START_PHASE at the phase to
# (re)start with. The *_ITERS values must be the ones the run was started with.
#
#   RESUME_BASE=<run dir> START_PHASE=train bash run_pipeline.sh    # continue train, then adapt
#   RESUME_BASE=<run dir> START_PHASE=adapt bash run_pipeline.sh    # start or continue adapt
#
# Inside START_PHASE the script looks for an intermediate checkpoint model_<N>.pt of that phase:
# if there is one the phase is resumed from the latest (same iteration counter, optimizers,
# schedules, curriculum bins); otherwise the phase starts from the final checkpoint of the
# previous phase. Extra arguments for a resumed train phase can be given in TRAIN_RESUME_ARGS.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)      # .../training/scripts
TRAINING_DIR=$(cd "$SCRIPT_DIR/.." && pwd)                    # .../training
SCRIPT="$SCRIPT_DIR/train.py"
TASK=${TASK:-LAC-G1-23dof-v0}
LOGROOT="${LOG_ROOT:-$TRAINING_DIR/logs}/$TASK"

NUM_ENVS=${NUM_ENVS:-8192}
TRAIN_ITERS=${TRAIN_ITERS:-20000}
ADAPT_ITERS=${ADAPT_ITERS:-10000}
FINETUNE_ITERS=${FINETUNE_ITERS:-0}
NPROC=${NPROC:-$(nvidia-smi -L 2>/dev/null | wc -l)}
[ "${NPROC:-0}" -ge 1 ] 2>/dev/null || NPROC=1
BACKUP_DIR=${BACKUP_DIR:-}
SAVE_ARGS=()
[ -n "${SAVE_INTERVAL:-}" ] && SAVE_ARGS=(--save_interval "$SAVE_INTERVAL")
CACHE_ARGS=()
[ -n "${FILE_CACHE:-}" ] && CACHE_ARGS=(--file_cache_capacity "$FILE_CACHE")
RESUME_BASE=${RESUME_BASE:-}
START_PHASE=${START_PHASE:-train}
TRAIN_RESUME_ARGS=${TRAIN_RESUME_ARGS:-}
# read by the train script, the runner and PPO; exported so that the torchrun children see it
export LAC_GPU_OFFSET=${LAC_GPU_OFFSET:-0}

echo "---- LAC training pipeline ----"
echo "task=$TASK  GPUs=$NPROC  first GPU=$LAC_GPU_OFFSET  envs/GPU=$NUM_ENVS  train=$TRAIN_ITERS adapt=$ADAPT_ITERS finetune=$FINETUNE_ITERS"
[ -n "${LAC_DATA:-}" ] || { echo "ERROR: LAC_DATA is not set (see training/README.md)"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ulimit -n 65535 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

if [ -n "$RESUME_BASE" ]; then
  BASE="$RESUME_BASE"
  [ -d "$BASE" ] || { echo "ERROR: RESUME_BASE is not a directory: $BASE"; exit 1; }
  TS=$(basename "$BASE"); TS=${TS%_pipeline}
  echo "resuming in: $BASE  (start phase = $START_PHASE)"
else
  TS=$(date +%Y-%m-%d_%H-%M-%S)
  BASE="$LOGROOT/${TS}_pipeline"
  echo "run directory: $BASE"
fi
mkdir -p "$BASE"

phase_num() { case "$1" in train) echo 1;; adapt) echo 2;; finetune) echo 3;; *) echo 0;; esac; }
START=$(phase_num "$START_PHASE")
[ "$START" -ge 1 ] || { echo "ERROR: invalid START_PHASE='$START_PHASE' (train|adapt|finetune)"; exit 1; }

# Latest intermediate checkpoint model_<N>.pt of a phase directory (not model_*_final.pt).
# Prints nothing, and still succeeds, when the directory or a checkpoint does not exist.
latest_ckpt() {
  [ -d "$1" ] || return 0
  ls "$1"/model_[0-9]*.pt 2>/dev/null \
    | sed -E 's#.*/model_([0-9]+)\.pt$#\1 &#' | sort -n -k1 | tail -1 | cut -d' ' -f2- || true
}

run_phase() {  # $1=phase  $2=log dir  $3=iterations  (rest: extra arguments)
  local phase="$1" logdir="$2" iters="$3"; shift 3
  mkdir -p "$logdir"
  echo "======== PHASE $phase  ->  $logdir  $(date) ========"
  if [ "$NPROC" -ge 2 ]; then
    torchrun --nproc_per_node="$NPROC" "$SCRIPT" \
      --task "$TASK" --phase "$phase" --num_envs "$NUM_ENVS" --iterations "$iters" \
      --distributed --headless --log_dir "$logdir" ${SAVE_ARGS[@]+"${SAVE_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} "$@" 2>&1 | tee "$logdir/stdout.log"
  else
    python "$SCRIPT" \
      --task "$TASK" --phase "$phase" --num_envs "$NUM_ENVS" --iterations "$iters" \
      --headless --device "cuda:$LAC_GPU_OFFSET" --log_dir "$logdir" ${SAVE_ARGS[@]+"${SAVE_ARGS[@]}"} \
      ${CACHE_ARGS[@]+"${CACHE_ARGS[@]}"} "$@" 2>&1 | tee "$logdir/stdout.log"
  fi
  local rc=${PIPESTATUS[0]}
  echo "======== PHASE $phase exit=$rc  $(date) ========"
  return $rc
}

# ---------- Phase 1: train ----------
TRAIN_CKPT="$BASE/train/model_train_final.pt"
if [ "$START" -le 1 ]; then
  if [ -f "$TRAIN_CKPT" ]; then
    echo "[INFO] train: $TRAIN_CKPT exists, phase complete, skipping."
  else
    [ "$TRAIN_ITERS" -gt 0 ] || { echo "ERROR: TRAIN_ITERS must be > 0"; exit 1; }
    RC=$(latest_ckpt "$BASE/train")
    if [ "$START" -eq 1 ] && [ -n "$RC" ]; then
      echo "[INFO] train: resuming from $RC"
      # shellcheck disable=SC2086
      run_phase train "$BASE/train" "$TRAIN_ITERS" --resume_path "$RC" $TRAIN_RESUME_ARGS
    else
      run_phase train "$BASE/train" "$TRAIN_ITERS"
    fi
  fi
fi
[ -f "$TRAIN_CKPT" ] || { echo "ERROR: train: $TRAIN_CKPT missing, abort"; exit 1; }

# ---------- Phase 2: adapt ----------
ADAPT_CKPT="$BASE/adapt/model_adapt_final.pt"
if [ "$START" -le 2 ] && [ "$ADAPT_ITERS" -gt 0 ]; then
  if [ -f "$ADAPT_CKPT" ]; then
    echo "[INFO] adapt: $ADAPT_CKPT exists, phase complete, skipping."
  else
    RC=$(latest_ckpt "$BASE/adapt")
    if [ "$START" -eq 2 ] && [ -n "$RC" ]; then
      echo "[INFO] adapt: resuming from $RC"
      run_phase adapt "$BASE/adapt" "$ADAPT_ITERS" --resume_path "$RC"
    else
      echo "[INFO] adapt: starting from $TRAIN_CKPT"
      run_phase adapt "$BASE/adapt" "$ADAPT_ITERS" --resume_path "$TRAIN_CKPT"
    fi
  fi
  [ -f "$ADAPT_CKPT" ] || { echo "ERROR: adapt: $ADAPT_CKPT missing, abort"; exit 1; }
elif [ "$ADAPT_ITERS" -le 0 ]; then
  echo "[INFO] ADAPT_ITERS=0: stopping after the train phase."
fi

# ---------- Phase 3: finetune (optional) ----------
if [ "$START" -le 3 ] && [ "$FINETUNE_ITERS" -gt 0 ]; then
  if [ ! -f "$ADAPT_CKPT" ]; then
    echo "[INFO] finetune: no adapt checkpoint ($ADAPT_CKPT), skipping."
  else
    FT_CKPT="$BASE/finetune/model_finetune_final.pt"
    if [ -f "$FT_CKPT" ]; then
      echo "[INFO] finetune: $FT_CKPT exists, phase complete, skipping."
    else
      RC=$(latest_ckpt "$BASE/finetune")
      if [ "$START" -eq 3 ] && [ -n "$RC" ]; then
        echo "[INFO] finetune: resuming from $RC"
        run_phase finetune "$BASE/finetune" "$FINETUNE_ITERS" --resume_path "$RC"
      else
        echo "[INFO] finetune: starting from $ADAPT_CKPT"
        run_phase finetune "$BASE/finetune" "$FINETUNE_ITERS" --resume_path "$ADAPT_CKPT"
      fi
      [ -f "$FT_CKPT" ] || { echo "ERROR: finetune: checkpoint missing, abort"; exit 1; }
    fi
  fi
else
  echo "[INFO] FINETUNE_ITERS=0: no finetune phase."
fi

if [ -n "$BACKUP_DIR" ]; then
  mkdir -p "$BACKUP_DIR/${TS}"
  cp -r "$BASE"/. "$BACKUP_DIR/${TS}/" 2>/dev/null || true
  echo "[$(date)] copied the run directory to $BACKUP_DIR/${TS}/"
fi
echo "[$(date)] pipeline complete: $BASE"
