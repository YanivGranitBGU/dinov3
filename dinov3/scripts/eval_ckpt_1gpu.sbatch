#!/bin/bash
#SBATCH --job-name=dinov3-eval
#SBATCH --partition=rtx3090
#SBATCH --qos=azencot
#SBATCH --gpus=rtx_3090:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --output=/home/yanivgra/dinov3/output/logs/eval_%j.out

set -euo pipefail
set -x

DINOV3_DIR="/home/yanivgra/dinov3"
CKPT_DIR="${1:?Usage: $0 <checkpoint_dir>}"

if [[ ! -d "$CKPT_DIR" ]]; then
  echo "[error] checkpoint dir not found: $CKPT_DIR"
  exit 1
fi

mkdir -p "$DINOV3_DIR/output/logs"

export DATA_ROOT="${DATA_ROOT:-/home/yanivgra/Frequency-masked-Embedding-Inference/datasets_clsa/UCR_CLSA}"
export OUTPUT_DIR="${OUTPUT_DIR:-$DINOV3_DIR/eval_ucr_clsa_dinov3}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-$CKPT_DIR/ema_backbone_merged_for_eval.pth}"
export CHECKPOINT_KEY="${CHECKPOINT_KEY:-model}"
export DATASET="${DATASET:-all}"
export LINEAR_FINETUNE="${LINEAR_FINETUNE:-true}"
export PRINT_LOGS="${PRINT_LOGS:-true}"
export COMPUTE_TSNE="${COMPUTE_TSNE:-false}"
export DEVICE="${DEVICE:-cuda:0}"
export USE_DATA_PARALLEL="${USE_DATA_PARALLEL:-false}"
export DEVICE_IDS="${DEVICE_IDS:-}"
export INCLUDE_EXCLUDED_DATASETS="${INCLUDE_EXCLUDED_DATASETS:-false}"
export MIN_TRAIN_SAMPLES_FOR_EVAL="${MIN_TRAIN_SAMPLES_FOR_EVAL:-30}"
export MIN_TEST_SAMPLES_FOR_EVAL="${MIN_TEST_SAMPLES_FOR_EVAL:-30}"
export MIN_SEQUENCE_LENGTH_FOR_EVAL="${MIN_SEQUENCE_LENGTH_FOR_EVAL:-30}"
export SKIP_NAN_INF_DATASETS="${SKIP_NAN_INF_DATASETS:-true}"
export ARCH="${ARCH:-dinov3_vitl16}"
export AVGPOOL_PATCHTOKENS="${AVGPOOL_PATCHTOKENS:-true}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export LINEAR_BATCH_SIZE="${LINEAR_BATCH_SIZE:-256}"
export LINEAR_EPOCHS="${LINEAR_EPOCHS:-100}"
export LR="${LR:-1e-3}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
export NUM_WORKERS="${NUM_WORKERS:-0}"
export SEED="${SEED:-0}"

RESULT_BASE="$(basename "$CKPT_DIR")"
export DELETE_CHECKPOINT_AFTER_EVAL="${DELETE_CHECKPOINT_AFTER_EVAL:-false}"
export RESULT_FILENAME="${RESULT_FILENAME:-eval_ucr_clsa_results_${RESULT_BASE}.json}"
export WANDB_PROJECT="${WANDB_PROJECT:-dinov3}"
export WANDB_GROUP="${WANDB_GROUP:-30EPOCHS_exp}"
export WANDB_NAME="${WANDB_NAME:-eval_${RESULT_BASE}}"
# Older train.py passed WANDB_NAME=<run>_eval_<iter>; strip the iteration suffix
# so every checkpoint of a training run resolves to the same companion run.
export WANDB_NAME="${WANDB_NAME%_${RESULT_BASE}}"
# Training iteration used as x-axis in W&B (checkpoint dirs are named by iteration).
export EVAL_ITERATION="${EVAL_ITERATION:-${RESULT_BASE//[^0-9]/}}"

# The trainer submits with --export=ALL, which leaks its own wandb service
# socket (WANDB_SERVICE) into this job; connecting to it fails on this node.
unset WANDB_SERVICE

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate dino_training311
export PYTHONPATH="$DINOV3_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$DINOV3_DIR"

echo "[eval] checkpoint dir: $CKPT_DIR"
echo "[eval] merged checkpoint: $CHECKPOINT_PATH"
echo "[eval] output dir: $OUTPUT_DIR"
echo "[eval] result file: $RESULT_FILENAME"

python "$DINOV3_DIR/tools/gather_merge_save_eval.py" "$CKPT_DIR"

bash "$DINOV3_DIR/dinov3/scripts/eval_ucr_clsa_script.sh"

JSON_PATH="$OUTPUT_DIR/json/$RESULT_FILENAME"
if [[ ! -f "$JSON_PATH" ]]; then
  echo "[error] missing eval JSON: $JSON_PATH"
  exit 1
fi

python - "$JSON_PATH" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

import wandb

json_path = Path(sys.argv[1])
with json_path.open("r") as f:
    payload = json.load(f)

config = payload.get("config", {})
summary = payload.get("summary", {})
results = payload.get("results", {})
ckpt_tag = json_path.stem

run_name = os.environ.get("WANDB_NAME") or f"eval_{ckpt_tag}"
# Stable id derived from the name: every checkpoint eval of a training run
# resumes the same W&B run and appends one point per dataset.
run_id = re.sub(r"[^a-zA-Z0-9._-]", "-", run_name)[:120]
iteration = os.environ.get("EVAL_ITERATION", "")
iteration = int(iteration) if iteration.isdigit() else None

run = wandb.init(
    project=os.environ.get("WANDB_PROJECT", "dinov3"),
    group=os.environ.get("WANDB_GROUP", "30EPOCHS_exp"),
    name=run_name,
    id=run_id,
    resume="allow",
)
run.config.update(
    {
        "arch": config.get("arch"),
        "dataset": config.get("dataset"),
        "mode": "eval_ucr_clsa",
    },
    allow_val_change=True,
)
# Plot every eval/* metric against training iteration instead of wandb's step.
run.define_metric("eval/iteration")
run.define_metric("eval/*", step_metric="eval/iteration")

metrics = {}
rows = []
for dataset_name, result in sorted(results.items()):
    if "acc1" not in result:
        continue
    acc1 = float(result["acc1"])
    metrics[f"eval/acc1/{dataset_name}"] = acc1
    rows.append([
        dataset_name,
        acc1,
        result.get("mode"),
        int(result.get("num_classes", 0)),
        int(result.get("train_size", 0)),
        int(result.get("test_size", 0)),
    ])

if rows:
    metrics["eval/results_table"] = wandb.Table(
        columns=["dataset", "acc1", "mode", "num_classes", "train_size", "test_size"],
        data=rows,
    )
metrics["eval/mean_acc1"] = summary.get("mean_acc1")
metrics["eval/num_datasets"] = summary.get("num_datasets")
metrics["eval/num_skipped"] = summary.get("num_skipped")
metrics["eval/num_success"] = summary.get("num_success")
if iteration is not None:
    metrics["eval/iteration"] = iteration

# Single log call -> one history row per checkpoint.
wandb.log(metrics)

run.finish()
print(json.dumps(summary, indent=2))
PY

echo "[done] evaluation job finished for $CKPT_DIR"

if [[ "$DELETE_CHECKPOINT_AFTER_EVAL" == "true" ]]; then
    echo "[cleanup] deleting checkpoint directory: $CKPT_DIR"
    rm -rf "$CKPT_DIR"
fi