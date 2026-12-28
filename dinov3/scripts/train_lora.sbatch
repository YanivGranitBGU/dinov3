#!/bin/bash
#
# Batch launcher for a LoRA training run. Replaces the interactive
# vscode.sh + tmux + srun --overlap dance: sbatch this and the run is detached
# from your shell, so an ssh drop cannot kill it (which it did twice on
# 2026-08-31), and the GPUs are released the moment training ends.
#
# Cores come from the partition default (DefCpuPerGPU=6 -> 12 for 2 GPUs);
# only memory is requested explicitly, and only because it was measured. The
# eval jobs' old 20 cores + 128G pinned to ONE gpu is what stranded whole nodes
# and got the account suspended -- request the ratio the work needs, not a node.
#
# --time is an upper bound, not a reservation: the job exits when training ends
# and the GPUs are freed immediately. 30 epochs x 8334 iters x ~0.39s is ~27h.
#
#SBATCH --job-name=dinov3-train
#SBATCH --qos=normal
# rtx_pro_6000 (96G, ise-6000p-*). No --partition: SLURM routes a typed GPU
# request to the gpu partition itself. The qos line above is what makes these
# reachable -- the azencot QOS sets gres/gpu:rtx_pro_6000=0 and is anyway capped
# per GPU type (rtx_6000 was 28/16 over), while normal QOS has no such cap.
#SBATCH --gpus=rtx_pro_6000:2
#SBATCH --mem-per-gpu=24G
#SBATCH --nodes=1
# --mem-per-gpu is set EXPLICITLY because the implicit default is partition-dependent:
# the `gpu` partition's JobDefaults give DefCpuPerGPU=6 / DefMemPerCPU=4096 = 24G per GPU,
# exactly cluster policy -- but `rtx4090` gives 10 cores per GPU, so the same no-directive
# job lands on 40G per GPU. The helpdesk flagged that on 2026-10-04 (jobs 21704726,
# 21718220, 21724876, 21822057, 21913661 et al: 80G held on 2 GPUs, 28% used).
# Relying on the partition default is what broke; naming the figure fixes it everywhere.
# Verified: job 21476474 requested cpu=1 and no memory, and was allocated
# cpu=6, mem=24G for its 1 GPU; 21459474 requested cpu=1 and got cpu=12 for 2 GPUs.
# (The ReqTRES line of a pending job shows mem=4G -- that is the request estimate,
# not the allocation.)
#
# A flat --mem=96G was the old value here and asked 48G/GPU on a 2-GPU job; the
# helpdesk flagged seven runs for it on 2026-09-20, all using 17-26% of what they held.
#
# History: jobs 20834666/20834698 died OUT_OF_MEMORY at epoch 2 on 48G total, rank 0
# peaking ~34.5G -- but that predates the FSDP2 post_forward_order leak monkeypatch in
# train.py. Every run since has sat at ~20G total, so 24G/GPU (48G on 2 GPUs) keeps the
# same ceiling those runs survived on while halving what is HELD. Raise --mem-per-gpu if
# a future config genuinely OOMs; never use a flat --mem, which does not scale per GPU.
#SBATCH --time=2-00:00:00
#SBATCH --output=/groups/azencot_group/yanivgra/dinov3/logs/train_%j.out
#
# Usage:
#   sbatch [--gpus=N] dinov3/scripts/train_lora.sbatch [extra omegaconf overrides]
# Env vars are read from your shell at submit time (sbatch exports them by
# default), e.g.:
#   RESUME_DIR=... MORLET_CHANNELS=phase sbatch dinov3/scripts/train_lora.sbatch

set -euo pipefail

# Best-effort: the group share is NOT mounted on every GPU node (verified missing
# on ise-6000-07, where jobs 21239505/21239510 died in 1s with 'Permission denied'
# before printing anything). Under `set -e` a failed mkdir kills the job, so the
# directory is created only when it can be, and OUTPUT_ROOT below is what decides
# where the run actually writes. Pass --output=<path on /home> when submitting to
# a node without the share, or SLURM cannot create the job log either.
mkdir -p "${LOG_ROOT:-/groups/azencot_group/yanivgra/dinov3/logs}" 2>/dev/null || true
cd /home/yanivgra/dinov3
source .venv/bin/activate

# One rank per allocated GPU, unless the caller pinned it.
# Must be SLURM_GPUS_ON_NODE (an integer), NOT SLURM_GPUS: with a typed request
# the latter is the literal gres string "rtx_pro_6000:2", which the launcher
# then feeds to torchrun --nproc_per_node and to arithmetic, failing under
# `set -u` with "rtx_pro_6000: unbound variable".
export NPROC_PER_NODE="${NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-2}}"

# Route evals to the uncapped QOS; the azencot QOS caps GPUs per account.
export EVAL_QOS="${EVAL_QOS:-normal}"

# Evaluate only every Nth epoch during training. The live evals are serialised by
# --dependency=singleton (one writer on the shared companion W&B run), and a sweep is
# ~45 min against a ~13 min epoch -- at N=1 the curve ends up ~15h behind a 30-epoch run.
# N=3 keeps it roughly in step; fill in the skipped checkpoints afterwards with
#   bash dinov3/scripts/backfill_evals.sh <run_dir> 10
# which runs them in parallel, writes JSON only, and leaves W&B to a single final pass.
export EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-3}"

# A descriptive name, since squeue truncates to 8 chars and every variant used to
# show as "dinov3-t". #SBATCH --job-name cannot read shell vars, so rename in-flight:
# scontrol takes effect immediately and squeue/sacct both show it.
_gb=$(( NPROC_PER_NODE * ${TARGET_BATCH_PER_GPU:-16} ))
# `|| true` is required: under `set -o pipefail` a grep that matches nothing exits 1
# and kills the whole script (this cost job 21497862, dead in 1s before training).
_gpu="$( { echo "${SLURM_JOB_GRES:-}${CUDA_VISIBLE_DEVICES:+ }" ; scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -oE 'rtx_[a-z0-9_]+' | head -1 ; } | grep -oE 'rtx_[a-z0-9_]+' | head -1 | sed 's/rtx_//;s/_//g' || true)"
# RUN_TAG appends whatever the run is actually testing. The name is built from the
# rendering and the hardware, so two arms of a sweep that differ only in an OmegaConf
# override (lora.r, say) would otherwise be indistinguishable in squeue.
_nm="d3-${GLOBAL_CROPS_SIZE:-224}px-band${MAGNITUDE_BAND:-0}-gb${_gb}-${_gpu:-gpu}x${NPROC_PER_NODE}${RUN_TAG:+-${RUN_TAG}}"
scontrol update jobid="$SLURM_JOB_ID" name="$_nm" 2>/dev/null || true
echo "[train] job name: $_nm"

export OUTPUT_ROOT="${OUTPUT_ROOT:-/groups/azencot_group/yanivgra/dinov3/output}"
# The corpus lives on the group share, NOT /mnt/archive: that archive mount is
# absent on some compute nodes (verified missing on ise-6000p-05, present on
# cs-pheno-05/12), so a job there dies at startup with "root does not exist"
# purely because of where it landed -- that killed job 20874517. The group
# share is mounted on every node sampled, including ise-6000p-05.
export CAUKER_ROOT="${CAUKER_ROOT:-/groups/azencot_group/yanivgra/dinov3/data/CauKer}"
export CORPUS="${CORPUS:-cauker}"
export MODEL_SIZE="${MODEL_SIZE:-large}"
export MORLET_CHANNELS="${MORLET_CHANNELS:-phase}"
export TARGET_BATCH_PER_GPU="${TARGET_BATCH_PER_GPU:-24}"
export TARGET_SAMPLES_PER_EPOCH="${TARGET_SAMPLES_PER_EPOCH:-400000}"
export LORA_MLP="${LORA_MLP:-1}"
# Each checkpoint is deleted once its eval job finishes. Set to false to keep
# them all (~200G per 30-epoch run) when you want to re-evaluate an epoch
# later without retraining -- note a deleted run dir also loses config.yaml.
# Keep checkpoints: deleting them cost jobs 20834666/20834698 their only
# resume point when they OOMed at epoch 2 -- the evals had already run and
# removed every checkpoint, so 4-5h of training was unrecoverable. A
# 30-epoch run is ~200G against 13T free on the share.
export DELETE_CHECKPOINT_AFTER_EVAL="${DELETE_CHECKPOINT_AFTER_EVAL:-false}"
# Distinct per job so concurrent runs on one node do not collide on the port.
export PET_MASTER_PORT="${PET_MASTER_PORT:-$((29500 + SLURM_JOB_ID % 1000))}"

echo "[train] job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpus=$NPROC_PER_NODE port=$PET_MASTER_PORT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

exec bash dinov3/scripts/run_simple_train_with_lora.sh -- "$@"
