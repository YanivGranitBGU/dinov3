# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

"""
Suggested file structure:

output_dir/
|-- ckpt/
|   |-- 0/
|   |-- 99/
|   |-- 199/
|   |-- 199_keep/
|   |-- 299/
|   `-- ...
`-- eval/
    `-- 0/
    `-- 99/
        `-- ckpt/

Distributed checkpointer docs:
- https://pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html
- https://pytorch.org/docs/stable/distributed.checkpoint.html
"""

import logging
import shutil
import subprocess
import tempfile
from enum import Enum
from pathlib import Path
from typing import List, Sequence, Set

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint.filesystem as dcpfs
import torch.distributed.checkpoint.state_dict as dcpsd
from torch.distributed.checkpoint.stateful import Stateful

logger = logging.getLogger("dinov3")


class CheckpointRetentionPolicy(Enum):
    ALL = "all"  # keep all checkpoints
    BEST = "best"
    LAST = "last"
    LAST_AND_BEST = "last_and_best"
    NONE = "none"  # do not keep any checkpoints

    @property
    def keep_filters(self) -> Set[str]:
        """Files that match these patterns are not deleted by cleanup"""
        if self == CheckpointRetentionPolicy.LAST:
            return set(["final"])
        if self == CheckpointRetentionPolicy.BEST:
            return set(["best"])
        if self == CheckpointRetentionPolicy.LAST_AND_BEST:
            return set(["final", "best"])
        if self == CheckpointRetentionPolicy.ALL:
            return set()
        return set()

    @property
    def max_to_keep(self) -> int | None:
        """
        maximum "periodic" checkpoints to keep concurrently, ie. saved with `step` and not `save`. `None` for keep all
        """
        if self == CheckpointRetentionPolicy.ALL:
            return None
        return 1


def save_checkpoint(
    ckpt_dir: str | Path,  # output_dir/ckpt/199
    *,
    iteration: int | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    overwrite: bool = True,
    process_group: dist.ProcessGroup = None,
    **others: Stateful,
):
    """Save a plain/DDP/FSDP/FSDP2 model, its optimizer, an integer iteration and other stateful objects."""
    rank = torch.distributed.get_rank(group=process_group)

    # Rank 0 checks if the checkpoint directory exists, but all ranks need to know if if exists,
    # so they can raise an error when overwrite is False. If overwrite is True, rank 0 will delete it
    # and other ranks wait for the deletion to finish.
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir_exists = [ckpt_dir.exists() if rank == 0 else None]
    src_rank = 0
    if process_group is not None:
        src_rank = torch.distributed.get_global_rank(group=process_group, group_rank=0)
    torch.distributed.broadcast_object_list(ckpt_dir_exists, src=src_rank, group=process_group)
    ckpt_dir_exists = ckpt_dir_exists[0]
    if ckpt_dir_exists:
        if overwrite:
            if rank == 0:
                if ckpt_dir.is_dir():
                    shutil.rmtree(ckpt_dir)
                else:
                    ckpt_dir.unlink()
                logger.info(f"Deleted: {ckpt_dir}")
            torch.distributed.barrier(group=process_group)
        else:
            raise RuntimeError(f"Checkpoint already exists: {ckpt_dir}")

    # Rank 0 creates a temporary directory for the checkpoint and broadcasts the name to all ranks.
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir_tmp = [tempfile.mkdtemp(dir=ckpt_dir.parent, prefix=ckpt_dir.name) if rank == 0 else None]
    torch.distributed.broadcast_object_list(ckpt_dir_tmp, src=src_rank, group=process_group)
    ckpt_dir_tmp = Path(ckpt_dir_tmp[0])

    to_save = {"iteration": iteration}
    to_save["model"] = dcpsd.get_model_state_dict(model)
    if optimizer is not None:
        to_save["optimizer"] = dcpsd.get_optimizer_state_dict(model, optimizer)
    to_save.update(others)
    # Debug: report LoRA adapter stats to help detect unexpected changes to adapters
    try:
        if rank == 0:
            lora_A_keys = []
            lora_B_keys = []
            lora_B_nonzero = []
            # Try to inspect the in-memory state dict (best-effort; some entries may be DTensor)
            state = None
            try:
                state = model.state_dict()
            except Exception:
                state = None
            if isinstance(state, dict):
                for k, v in state.items():
                    low_k = k.lower()
                    if ".lora_a" in low_k or ".lora_a" in k:
                        lora_A_keys.append(k)
                    if ".lora_b" in low_k or ".lora_b" in k:
                        lora_B_keys.append(k)
                        try:
                            if isinstance(v, torch.Tensor) and torch.any(v.float() != 0):
                                lora_B_nonzero.append(k)
                        except Exception:
                            # ignore inspection failures
                            pass
            logger.info(
                "LoRA adapter stats before save: A_keys=%d, B_keys=%d, B_nonzero=%d",
                len(lora_A_keys),
                len(lora_B_keys),
                len(lora_B_nonzero),
            )
    except Exception:
        logger.exception("Failed to compute LoRA stats before checkpoint save")
    dcp.save(
        to_save,
        storage_writer=dcpfs.FileSystemWriter(ckpt_dir_tmp),
        process_group=process_group,
    )

    # Rank 0 renames the temporary directory to the final checkpoint directory. All ranks wait for the rename.
    if rank == 0:
        ckpt_dir_tmp.rename(ckpt_dir)
    torch.distributed.barrier()

    logger.info(f"Saved: {ckpt_dir}")


def load_checkpoint(
    ckpt_dir: str | Path,  # output_dir/ckpt/199
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    strict_loading: bool = True,
    process_group: dist.ProcessGroup = None,
    **others: Stateful,
) -> int | None:
    """
    Load a plain/DDP/FSDP/FSDP2 model, its optimizer, an integer iteration and other stateful objects.
    Can you take a checkpoint saved on N ranks and load it on M ranks? Sure you can!
    Activation checkpointing and torch-compile can also be different between save and load, no problem.
    """
    ckpt_dir = Path(ckpt_dir)
    to_load = {"iteration": None}
    to_load["model"] = dcpsd.get_model_state_dict(model)
    if optimizer is not None:
        to_load["optimizer"] = dcpsd.get_optimizer_state_dict(model, optimizer)
    to_load.update(others)
    dcp.load(
        to_load,
        storage_reader=dcpfs.FileSystemReader(ckpt_dir),
        planner=dcp.default_planner.DefaultLoadPlanner(allow_partial_load=not strict_loading),
        process_group=process_group,
    )
    iteration = to_load["iteration"]
    dcpsd.set_model_state_dict(model, to_load["model"])
    if optimizer is not None:
        dcpsd.set_optimizer_state_dict(model, optimizer, to_load["optimizer"])
    logger.info(f"Loaded: {ckpt_dir}")
    return iteration


def register_dont_save_hooks(module: torch.nn.Module, dont_save: Sequence[str]):
    """
    Registers save/load state dict hooks such that the weights in `dont_save` are not persisted in the checkpoint.

    Typical use case: a classification model composed of a frozen backbone and a trainable head.
    If the frozen backbone is loaded from torch hub, it does't make sense to save a copy of it in each checkpoint.
    """

    def state_dict_post_hook(module, state_dict, prefix, local_metadata):
        # Remove frozen weights so they won't get saved.
        # If this module is not the top-level module, its weights will have a prefix in the state dict.
        nonlocal _dont_save
        for k in _dont_save:
            del state_dict[prefix + k]

    def load_state_dict_pre_hook(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # This pre hook exists only to pass the prefix to the post hook when loading the state dict.
        nonlocal _prefix
        assert _prefix is None
        _prefix = prefix

    def load_state_dict_post_hook(module, incompatible_keys):
        # Remove the frozen weights from the missing keys so they don't raise an error.
        nonlocal _prefix
        assert _prefix is not None
        to_remove = []
        for missing_key in incompatible_keys.missing_keys:
            k = missing_key.removeprefix(_prefix)
            k = k.replace("_checkpoint_wrapped_module.", "")  # Added by activation checkpointing
            if k in _dont_save:
                to_remove.append(missing_key)
        for r in to_remove:
            incompatible_keys.missing_keys.remove(r)
        _prefix = None

    _dont_save = set(name.replace("_checkpoint_wrapped_module.", "") for name in dont_save)
    _prefix = None
    module.register_state_dict_post_hook(state_dict_post_hook)
    module.register_load_state_dict_pre_hook(load_state_dict_pre_hook)
    module.register_load_state_dict_post_hook(load_state_dict_post_hook)


def find_all_checkpoints(ckpt_dir: Path | str) -> list[Path]:
    """Find all checkpoints in a directory, i.e. subdirs with integer name. Sorted from first to last."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    checkpoints = [p for p in ckpt_dir.iterdir() if p.is_dir() and _is_int(p.name)]
    checkpoints.sort(key=lambda p: int(p.name))
    return checkpoints


def find_latest_checkpoint(ckpt_dir: Path | str) -> Path | None:
    """Find the latest checkpoint in a directory, i.e. the subdir with the highest integer name."""
    checkpoints = find_all_checkpoints(ckpt_dir)
    if len(checkpoints) == 0:
        return None
    return checkpoints[-1]


def keep_last_n_checkpoints(ckpt_dir: Path | str, n: int | None):
    """In a directory with integer-named subdirs, keep only the n subdirs with the highest number."""
    if n is None:
        return
    checkpoints = find_all_checkpoints(ckpt_dir)
    for ckpt_dir in checkpoints[:-n]:
        try:
            shutil.rmtree(ckpt_dir)
            logger.info(f"Deleted: {ckpt_dir}")
        except Exception:
            logger.exception(f"Failed to delete: {ckpt_dir}")


def keep_checkpoint_copy(src: Path | str):
    """Copy a file/directory next to itself with a _keep suffix. Files are hardlinked."""
    src = Path(src)
    dst = src.parent / f"{src.name}_keep"
    subprocess.check_output(["cp", "--recursive", "--link", src, dst])
    logger.info(f"Copied: {src} -> {dst}")


def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except ValueError:
        return False


def _normalize_checkpoint_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    for key, tensor in state_dict.items():
        normalized_key = key
        if normalized_key.startswith("module."):
            normalized_key = normalized_key[len("module.") :]
        if normalized_key.startswith("backbone."):
            normalized_key = normalized_key[len("backbone.") :]
        cleaned[normalized_key] = tensor
    return cleaned


def _score_state_dict_match(
    state_dict: dict[str, torch.Tensor], target: torch.nn.Module, skip_load_keys: List[str] | None = None
) -> int:
    skip_load_keys = skip_load_keys or []
    target_state_dict = target.state_dict()
    # Filter out keys that should be skipped (e.g., LoRA adapter keys for pretrained checkpoints without LoRA).
    target_state_dict_filtered = {}
    for k, v in target_state_dict.items():
        # Skip keys that match skip_load_keys
        if any(skip_key in k for skip_key in skip_load_keys):
            continue
        target_state_dict_filtered[k] = v
    return len(set(state_dict.keys()) & set(target_state_dict_filtered.keys()))


def init_fsdp_model_from_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    skip_load_keys: List[str] | None = None,
    keys_not_sharded: List[str] | None = None,
    process_group: dist.ProcessGroup = None,
):
    skip_load_keys = skip_load_keys or []
    keys_not_sharded = keys_not_sharded or []

    if not Path(checkpoint_path).is_dir():  # PyTorch standard checkpoint
        logger.info(f"Loading pretrained weights from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            for checkpoint_key in ("teacher", "model", "state_dict"):
                if checkpoint_key in checkpoint and isinstance(checkpoint[checkpoint_key], dict):
                    checkpoint = checkpoint[checkpoint_key]
                    break
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

        candidate_state_dicts = [
            ("raw", checkpoint),
            ("normalized", _normalize_checkpoint_state_dict(checkpoint)),
        ]
        candidate_targets = [("model", model)]
        if hasattr(model, "backbone") and isinstance(getattr(model, "backbone"), torch.nn.Module):
            candidate_targets.append(("backbone", getattr(model, "backbone")))

        # LOG 1: what are we scoring against?
        logger.info(f"Checkpoint has {len(checkpoint)} keys, e.g.: {list(checkpoint.keys())[:5]}")
        for target_name, target in candidate_targets:
            target_keys = list(target.state_dict().keys())
            logger.info(f"Target '{target_name}' has {len(target_keys)} keys, e.g.: {target_keys[:5]}")

        best_score = -1
        best_target = model
        best_target_name = "model"
        best_state_dict = checkpoint
        best_variant_name = "raw"
        for target_name, target in candidate_targets:
            for variant_name, state_dict in candidate_state_dicts:
                score = _score_state_dict_match(state_dict, target, skip_load_keys)
                # LOG 2: which combination wins and with what score?
                logger.info(f"Score for target='{target_name}', variant='{variant_name}': {score}")
                if score > best_score:
                    best_score = score
                    best_target = target
                    best_target_name = target_name
                    best_state_dict = state_dict
                    best_variant_name = variant_name

        if best_score <= 0:
            raise ValueError(f"Checkpoint at {checkpoint_path} does not match model or backbone state dict keys")

        logger.info(
            f"Matched checkpoint {checkpoint_path} to {best_target_name} using {best_variant_name} keys "
            f"({best_score} overlapping parameters)"
        )
        from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

        if process_group is None:
            world_mesh = init_device_mesh(
                "cuda",
                mesh_shape=(dist.get_world_size(),),
                mesh_dim_names=("dp",),
            )
        else:
            world_mesh = DeviceMesh.from_group(process_group, "cuda")

        model_state_dict_keys = set(best_target.state_dict().keys())
        key_mapping = {}  # Maps checkpoint key to final model key
        for ckpt_key in best_state_dict.keys():
            if any(skip_load_key in ckpt_key for skip_load_key in skip_load_keys):
                continue
            if ckpt_key in model_state_dict_keys:
                key_mapping[ckpt_key] = ckpt_key

        # LOG 3: how many keys actually mapped?
        logger.info(f"Key mapping: {len(key_mapping)}/{len(best_state_dict)} checkpoint keys mapped")
        # LOG 4: concrete examples of the actual mappings built
        logger.info(f"Example mappings: { {k: key_mapping[k] for k in list(key_mapping.keys())[:5]} }")
        # LOG 5: which keys had no match — these weights will silently not load
        unmapped = [
            k for k in best_state_dict.keys() if k not in key_mapping and not any(s in k for s in skip_load_keys)
        ]
        logger.info(f"Unmapped keys ({len(unmapped)}): {unmapped[:10]}")

        # Distribute tensors based on checkpoint key names, but check against both checkpoint and model key patterns
        chkpt = {}
        for ckpt_key, tensor in best_state_dict.items():
            if ckpt_key not in key_mapping:
                continue  # Skip keys that won't be loaded
            should_shard = True
            for key_not_sharded_pattern in keys_not_sharded:
                if key_not_sharded_pattern in ckpt_key:
                    should_shard = False
                    break
                pattern_without_backbone = key_not_sharded_pattern.replace("backbone.", "")
                if pattern_without_backbone in ckpt_key:
                    should_shard = False
                    break

            if should_shard:
                chkpt[ckpt_key] = torch.distributed.tensor.distribute_tensor(tensor, world_mesh, src_data_rank=None)
            else:
                chkpt[ckpt_key] = tensor

        # Build load_target with properly mapped keys
        load_target = {}
        for ckpt_key, tensor in chkpt.items():
            final_model_key = key_mapping[ckpt_key]
            load_target[final_model_key] = tensor
        msg = best_target.load_state_dict(load_target, strict=False)
        # LOG 6: PyTorch's own report — missing=stayed as random init, unexpected=had no home in model
        logger.info(
            f"Loaded checkpoint from {checkpoint_path} with {len(msg.missing_keys)} missing keys and "
            f"{len(msg.unexpected_keys)} unexpected keys"
        )
        if msg.missing_keys:
            # Report a small sample of missing keys as before
            logger.info(f"Missing keys sample: {sorted(msg.missing_keys)[:10]}")
            try:
                # Count how many missing keys are NOT LoRA-related (i.e., do not contain 'lora_')
                non_lora_missing = [k for k in msg.missing_keys if "lora_" not in k.lower()]
                logger.info(
                    "Missing non-LoRA keys: %d (out of %d missing keys). Sample: %s",
                    len(non_lora_missing),
                    len(msg.missing_keys),
                    sorted(non_lora_missing)[:10],
                )
            except Exception:
                # If anything goes wrong while analyzing, fall back to the original behavior
                logger.exception("Failed to compute non-LoRA missing keys summary")
        if msg.unexpected_keys:
            logger.info(f"Unexpected keys sample: {sorted(msg.unexpected_keys)[:10]}")
    else:  # DCP checkpoint
        load_checkpoint(ckpt_dir=checkpoint_path, model=model, process_group=process_group)


# Initialize a standard non distributed PyTorch model from PyTorch standard checkpoint for evals
def init_model_from_checkpoint_for_evals(
    model: torch.nn.Module, pretrained_weights: str | Path, checkpoint_key: str = None
):
    state_dict = torch.load(pretrained_weights, map_location="cpu")
    if checkpoint_key is not None and checkpoint_key in state_dict:
        logger.info(f"Take key {checkpoint_key} in provided checkpoint dict")
        state_dict = state_dict[checkpoint_key]
    # remove `module.` prefix
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    # remove `backbone.` prefix induced by multicrop wrapper
    state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=False)
    logger.info("Pretrained weights found at {} and loaded with msg: {}".format(pretrained_weights, msg))


def cleanup_checkpoint(ckpt_dir: str, checkpoint_retention_policy: CheckpointRetentionPolicy):
    """
    ckpt_dir is the directory containing each individual checkpoint directories (either at iteration, best (validation performance) or final)
    |-- ckpt_dir/
    |   |-- 0/
    |       |--checkpoint.pth  or dcp_sharded_checkpoint_dir
    |   |-- 99/
            |--checkpoint.pth or dcp_sharded_checkpoint_dir
    |   |-- 199/
            |--checkpoint.pth or dcp_sharded_checkpoint_dir
    |   |-- best/
            |--checkpoint.pth or dcp_sharded_checkpoint_dir
    |   |-- 299/
            |--checkpoint.pth or dcp_sharded_checkpoint_dir
    |   |-- final/
            |--checkpoint.pth or dcp_sharded_checkpoint_dir
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    checkpoint_filters = checkpoint_retention_policy.keep_filters
    checkpoints = [p for p in ckpt_dir.iterdir() if p.is_dir()]
    for checkpoint in checkpoints:
        if checkpoint in checkpoint_filters:
            continue
        try:
            shutil.rmtree(checkpoint)
            logger.info(f"Deleted: {checkpoint}")
        except Exception:
            logger.exception(f"Failed to delete: {checkpoint}")
