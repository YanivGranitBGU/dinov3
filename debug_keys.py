#!/usr/bin/env python3
"""Debug script to inspect model state dict keys with and without LoRA."""

import torch
from omegaconf import OmegaConf
from dinov3.models import build_model_from_cfg
from dinov3.configs import get_default_config
from peft import LoraConfig, get_peft_model

# Load config
cfg = get_default_config()
cfg = OmegaConf.merge(cfg, OmegaConf.load("dinov3/configs/ssl_default_config.yaml"))

# Build backbone without LoRA
print("=" * 80)
print("Building backbone WITHOUT LoRA")
print("=" * 80)
student_backbone, _, _ = build_model_from_cfg(cfg)
state_dict_no_lora = student_backbone.state_dict()
print(f"Total keys: {len(state_dict_no_lora)}")
print("\nFirst 10 keys:")
for i, k in enumerate(list(state_dict_no_lora.keys())[:10]):
    print(f"  {k}")

# Load checkpoint
print("\n" + "=" * 80)
print("Loading checkpoint")
print("=" * 80)
checkpoint_path = cfg.student.resume_from_teacher_chkpt
checkpoint = torch.load(checkpoint_path, map_location="cpu")
if isinstance(checkpoint, dict):
    for ckpt_key in ("teacher", "model", "state_dict"):
        if ckpt_key in checkpoint and isinstance(checkpoint[ckpt_key], dict):
            checkpoint = checkpoint[ckpt_key]
            break
print(f"Checkpoint keys: {len(checkpoint)}")
print("\nFirst 10 checkpoint keys:")
for i, k in enumerate(list(checkpoint.keys())[:10]):
    print(f"  {k}")

# Build backbone WITH LoRA
print("\n" + "=" * 80)
print("Building backbone WITH LoRA")
print("=" * 80)
student_backbone_lora, _, _ = build_model_from_cfg(cfg)
lora_cfg = LoraConfig(
    r=cfg.lora.r,
    lora_alpha=cfg.lora.alpha,
    lora_dropout=cfg.lora.dropout,
    target_modules=list(cfg.lora.target_modules),
    bias="none",
)
student_backbone_lora = get_peft_model(student_backbone_lora, lora_cfg)
state_dict_with_lora = student_backbone_lora.state_dict()
print(f"Total keys: {len(state_dict_with_lora)}")
print("\nFirst 20 keys (showing LoRA structure):")
for i, k in enumerate(list(state_dict_with_lora.keys())[:20]):
    print(f"  {k}")

# Find keys containing LoRA
print("\n" + "=" * 80)
print("Keys containing 'lora' patterns")
print("=" * 80)
lora_patterns = ["lora_A", "lora_B", "lora_embedding", "lora_dropout", "lora_magnitude_vector", "base_layer"]
for pattern in lora_patterns:
    matching = [k for k in state_dict_with_lora.keys() if pattern in k]
    print(f"\n'{pattern}': {len(matching)} keys")
    if matching:
        print(f"  Examples: {matching[:3]}")

# Check overlap
print("\n" + "=" * 80)
print("Key overlap analysis")
print("=" * 80)
checkpoint_keys = set(checkpoint.keys())
model_keys_no_lora = set(state_dict_no_lora.keys())
model_keys_with_lora = set(state_dict_with_lora.keys())

overlap_no_lora = checkpoint_keys & model_keys_no_lora
overlap_with_lora = checkpoint_keys & model_keys_with_lora

print(f"Checkpoint keys: {len(checkpoint_keys)}")
print(f"Model keys (no LoRA): {len(model_keys_no_lora)}")
print(f"Model keys (with LoRA): {len(model_keys_with_lora)}")
print(f"Overlap (checkpoint vs no-LoRA model): {len(overlap_no_lora)}")
print(f"Overlap (checkpoint vs with-LoRA model): {len(overlap_with_lora)}")

# Try filtering
print("\n" + "=" * 80)
print("Filtering analysis (removing LoRA keys)")
print("=" * 80)
skip_keys = ["lora_A", "lora_B", "lora_embedding", "lora_dropout", "lora_magnitude_vector"]
filtered_keys = {k for k in model_keys_with_lora if not any(skip in k for skip in skip_keys)}
overlap_filtered = checkpoint_keys & filtered_keys
print(f"Model keys with LoRA (filtered): {len(filtered_keys)}")
print(f"Overlap (checkpoint vs filtered with-LoRA model): {len(overlap_filtered)}")

if len(overlap_filtered) > 0:
    print(f"\nFirst 5 overlapping keys:")
    for k in list(overlap_filtered)[:5]:
        print(f"  {k}")
