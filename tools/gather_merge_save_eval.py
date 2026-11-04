#!/usr/bin/env python3
"""Gather EMA backbone from a DCP checkpoint, merge LoRA into the ViT, and save a .pth.

This script:
1. Reads tensors with prefix `model.model_ema.backbone.*` from a DCP checkpoint dir.
2. Builds the matching `dinov3_vit{s,b,l}16(pretrained=False)`, inferred from the checkpoint.
3. Applies manual LoRA wrappers when LoRA keys are present.
4. Loads gathered weights into the model.
5. Merges LoRA adapters into base weights.
6. Saves final model state dict as a single .pth inside the same checkpoint directory.

Usage:
  python tools/gather_merge_save_eval.py /path/to/ckpt_dir
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint.filesystem as dcpfs
from omegaconf import OmegaConf
from torch import nn

from dinov3.hub.backbones import dinov3_vitb16, dinov3_vitl16, dinov3_vits16
from dinov3.layers.loralinear import LoRALinear, apply_manual_lora, merge_all_lora_layers

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("dinov3")


def _gather_ema_backbone_tensors(dcp_path: Path) -> dict[str, torch.Tensor]:
    reader = dcpfs.FileSystemReader(dcp_path)
    md = reader.read_metadata()

    if not hasattr(md, "state_dict_metadata"):
        raise ValueError("Checkpoint missing state_dict_metadata")

    all_keys = sorted(md.state_dict_metadata.keys())
    ema_keys = [k for k in all_keys if k.startswith("model.model_ema.backbone")]
    if not ema_keys:
        raise ValueError("No EMA backbone keys found in checkpoint")

    logger.info("Found %d EMA backbone keys", len(ema_keys))

    # Create correctly-shaped placeholders and let DCP populate them.
    to_load: dict[str, torch.Tensor] = {}
    for key in ema_keys:
        entry = md.state_dict_metadata[key]
        shape = tuple(entry.size) if hasattr(entry, "size") else tuple(entry.shape)
        to_load[key] = torch.zeros(shape, dtype=torch.float32)

    dcp.load(
        to_load,
        storage_reader=dcpfs.FileSystemReader(dcp_path),
        planner=dcp.default_planner.DefaultLoadPlanner(allow_partial_load=True),
        process_group=None,
    )

    # Remove training-time prefixes to match model.state_dict() key style.
    cleaned: dict[str, torch.Tensor] = {}
    prefix = "model.model_ema.backbone."
    for key, tensor in to_load.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        clean_key = key[len(prefix) :] if key.startswith(prefix) else key
        clean_key = clean_key.replace("base_model.model.", "")
        if clean_key.startswith("backbone."):
            clean_key = clean_key[len("backbone.") :]
        cleaned[clean_key] = tensor.cpu()

    return cleaned


# embed_dim uniquely identifies the three /16 variants we train with.
_ARCH_BY_EMBED_DIM = {
    384: ("dinov3_vits16", dinov3_vits16),
    768: ("dinov3_vitb16", dinov3_vitb16),
    1024: ("dinov3_vitl16", dinov3_vitl16),
}
_ARCH_BY_CFG_NAME = {"vit_small": "dinov3_vits16", "vit_base": "dinov3_vitb16", "vit_large": "dinov3_vitl16"}


def _build_backbone_for_checkpoint(gathered: dict[str, torch.Tensor], run_cfg) -> nn.Module:
    """Pick the ViT variant from the checkpoint's own tensors.

    Inferring from `cls_token` rather than trusting `student.arch` keeps this
    correct when a run config is missing or was edited after training; the config
    is only used to warn about a disagreement.
    """
    cls_token = gathered.get("cls_token")
    if cls_token is None:
        raise ValueError("Checkpoint has no `cls_token`; cannot infer the ViT architecture")
    embed_dim = cls_token.shape[-1]
    if embed_dim not in _ARCH_BY_EMBED_DIM:
        raise ValueError(f"Unsupported embed_dim={embed_dim}; expected one of {sorted(_ARCH_BY_EMBED_DIM)}")
    arch_name, builder = _ARCH_BY_EMBED_DIM[embed_dim]

    cfg_arch = run_cfg.get("student", {}).get("arch") if run_cfg is not None else None
    if cfg_arch and _ARCH_BY_CFG_NAME.get(cfg_arch, cfg_arch) != arch_name:
        logger.warning(
            "config.yaml student.arch=%s disagrees with checkpoint embed_dim=%d; using %s",
            cfg_arch,
            embed_dim,
            arch_name,
        )

    logger.info("Building %s (embed_dim=%d) from checkpoint", arch_name, embed_dim)
    return builder(pretrained=False)


def gather_merge_and_save(
    checkpoint_dir: str | Path,
    output_name: str = "ema_backbone_merged_for_eval.pth",
) -> Path:
    dcp_path = Path(checkpoint_dir)
    if not dcp_path.is_dir():
        raise ValueError(f"Checkpoint path is not a directory: {dcp_path}")

    gathered = _gather_ema_backbone_tensors(dcp_path)
    logger.info("Gathered tensors: %d", len(gathered))

    # Each run writes its resolved config next to ckpt/.
    run_config = dcp_path.parent.parent / "config.yaml"
    run_cfg = OmegaConf.load(run_config) if run_config.is_file() else None

    model = _build_backbone_for_checkpoint(gathered, run_cfg)

    has_lora_keys = any("lora" in key.lower() for key in gathered.keys())
    if has_lora_keys:
        # Infer the rank from the checkpoint rather than hardcoding it: lora_A has
        # shape [rank, in_features]. A hardcoded rank silently desyncs from
        # `lora.r` in the training config and every key fails with a size mismatch.
        lora_a_shapes = {t.shape[0] for k, t in gathered.items() if k.endswith("lora_A")}
        if len(lora_a_shapes) != 1:
            raise ValueError(f"Could not infer a single LoRA rank from checkpoint, found: {sorted(lora_a_shapes)}")
        rank = lora_a_shapes.pop()

        # `scaling = alpha / rank`, so alpha must match training too, but it is not
        # recoverable from the tensors; read it from the run config instead and only
        # fall back to the historical default.
        alpha, target_modules = 32.0, ["qkv", "proj"]
        if run_cfg is not None:
            lora_cfg = run_cfg.get("lora", {})
            alpha = float(lora_cfg.get("alpha", alpha))
            target_modules = list(lora_cfg.get("target_modules", target_modules))
            if int(lora_cfg.get("r", rank)) != rank:
                logger.warning(
                    "config.yaml lora.r=%s disagrees with checkpoint rank=%d; using the checkpoint",
                    lora_cfg.get("r"),
                    rank,
                )
        else:
            logger.warning(
                "No run config at %s; assuming alpha=%s, target_modules=%s", run_config, alpha, target_modules
            )

        model = apply_manual_lora(
            model,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            dropout=0.1,
        )
        logger.info("Applied manual LoRA wrappers (rank=%d, alpha=%s, scaling=%.4f)", rank, alpha, alpha / rank)

    model_sd = model.state_dict()
    mapped: dict[str, torch.Tensor] = {}
    for gkey, tensor in gathered.items():
        if gkey in model_sd:
            mapped[gkey] = tensor
            continue
        prefixed = f"backbone.{gkey}"
        if prefixed in model_sd:
            mapped[prefixed] = tensor

    msg = model.load_state_dict(mapped, strict=False)
    if msg.missing_keys:
        logger.info("Missing keys while loading gathered EMA: %d", len(msg.missing_keys))
    else:
        logger.info("Missing keys while loading gathered EMA: 0")
    if msg.unexpected_keys:
        logger.info("Unexpected keys while loading gathered EMA: %d", len(msg.unexpected_keys))
    else:
        logger.info("Unexpected keys while loading gathered EMA: 0")

    lora_modules = [m for m in model.modules() if isinstance(m, LoRALinear)]
    if lora_modules:
        logger.info("Merging LoRA adapters for %d wrapped modules", len(lora_modules))
        merge_all_lora_layers(model)

    out_path = dcp_path / output_name
    out_sd = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(out_sd, out_path)

    lora_a_count = sum(1 for k in gathered if "lora_A" in k)
    lora_b_keys = [k for k in gathered if "lora_B" in k]
    lora_b_zero_count = sum(1 for k in lora_b_keys if torch.all(gathered[k] == 0))

    print(f"Saved: {out_path}")
    print(f"Gathered tensors: {len(gathered)}")
    print(f"Mapped tensors into model: {len(mapped)}")
    print(f"LoRA A tensors (gathered): {lora_a_count}")
    print(f"LoRA B tensors (gathered): {len(lora_b_keys)}")
    print(f"LoRA B all-zero tensors (gathered): {lora_b_zero_count}")

    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", help="DCP checkpoint directory (contains .metadata and *.distcp)")
    parser.add_argument(
        "--output-name",
        default="ema_backbone_merged_for_eval.pth",
        help="Output .pth filename to write inside checkpoint_dir",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    gather_merge_and_save(args.checkpoint_dir, args.output_name)
