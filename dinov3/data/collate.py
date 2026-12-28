# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import random

import torch


# Convert sample index/target values to scalar ints for stable JSON/log output.
# Non-scalar or unsupported values fall back to `default` to avoid collate-time failures.
def _safe_int(value, default=-1):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return int(value.item())
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def collate_data_and_cast(
    samples_list,
    mask_ratio_tuple,
    mask_probability,
    dtype,
    n_tokens=None,
    mask_generator=None,
    random_circular_shift=False,
    local_batch_size=None,
):
    n_global_crops = len(samples_list[0][0]["global_crops"])
    n_local_crops = len(samples_list[0][0]["local_crops"])

    collated_global_crops = torch.stack(
        [s[0]["global_crops"][i] for i in range(n_global_crops) for s in samples_list]
    )  # [n_global_crops, B, ...]
    collated_local_crops = torch.stack([s[0]["local_crops"][i] for i in range(n_local_crops) for s in samples_list])
    if "gram_teacher_crops" in samples_list[0][0]:
        collated_gram_teacher_crops = torch.stack(
            [s[0]["gram_teacher_crops"][i] for i in range(n_global_crops) for s in samples_list]
        )  # [n_global_crops, B, ...]
    else:
        collated_gram_teacher_crops = None

    if local_batch_size is not None:
        # multi-distillation case, number of masks is different because the number of samples masked
        # is different of the number of samples passed into the teacher initially
        B = n_global_crops * local_batch_size
    else:
        B = len(collated_global_crops)
    N = n_tokens
    n_samples_masked = int(B * mask_probability)
    probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)
    upperbound = 0
    masks_list = []
    for i in range(0, n_samples_masked):
        prob_max = probs[i + 1]
        mask = torch.BoolTensor(mask_generator(int(N * prob_max)))
        if random_circular_shift:  # apply le random circular shift to
            shift_x, shift_y = (
                random.randint(0, mask.shape[0] - 1),
                random.randint(0, mask.shape[1] - 1),
            )
            mask = torch.roll(mask, (shift_x, shift_y), (0, 1))
        masks_list.append(mask)
        upperbound += int(N * prob_max)
    for _ in range(n_samples_masked, B):
        masks_list.append(torch.BoolTensor(mask_generator(0)))

    random.shuffle(masks_list)

    sample_indices = []
    sample_targets = []
    for s in samples_list:
        target = s[1]
        if isinstance(target, tuple) and len(target) == 2:
            sample_idx, sample_target = target
        else:
            sample_idx, sample_target = -1, target
        sample_indices.append(_safe_int(sample_idx, default=-1))
        sample_targets.append(_safe_int(sample_target, default=-1))

    collated_masks = torch.stack(masks_list).flatten(1)
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]

    out = {
        "collated_global_crops": collated_global_crops.to(dtype),
        "collated_local_crops": collated_local_crops.to(dtype),
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long),
        "sample_indices": torch.tensor(sample_indices, dtype=torch.long),
        "sample_targets": torch.tensor(sample_targets, dtype=torch.long),
    }
    if collated_gram_teacher_crops is not None:
        out["collated_gram_teacher_crops"] = collated_gram_teacher_crops.to(dtype)
    # Crop geometry for the band loss, crop-major like the crops themselves: [n_crops * B, 2]
    # (mixed-view batches: plain line/window crops carry no geometry, so require it on every sample)
    if all("global_crops_geom" in s[0] and "local_crops_geom" in s[0] for s in samples_list):
        out["global_crops_geom"] = torch.tensor(
            [s[0]["global_crops_geom"][i] for i in range(n_global_crops) for s in samples_list], dtype=torch.float32
        )
        out["local_crops_geom"] = torch.tensor(
            [s[0]["local_crops_geom"][i] for i in range(n_local_crops) for s in samples_list], dtype=torch.float32
        )
    # Line-teacher targets (dinov3/train/line_distill.py), crop-major like the crops: [n * B, 1, H, W]
    if all("global_crops_line" in s[0] for s in samples_list):
        n_line_local = len(samples_list[0][0]["local_crops_line"])
        out["global_crops_line"] = torch.stack(
            [s[0]["global_crops_line"][i] for i in range(n_global_crops) for s in samples_list]
        )
        out["local_crops_line"] = torch.stack(
            [s[0]["local_crops_line"][i] for i in range(n_line_local) for s in samples_list]
        )
        if all("global_crops_line_neg" in s[0] for s in samples_list):  # phase-hard negatives, same layout
            out["global_crops_line_neg"] = torch.stack(
                [s[0]["global_crops_line_neg"][i] for i in range(n_global_crops) for s in samples_list]
            )
            out["local_crops_line_neg"] = torch.stack(
                [s[0]["local_crops_line_neg"][i] for i in range(n_line_local) for s in samples_list]
            )
    # Full-height student views of the line-teacher crops (line_distill.full_height), crop-major: [n * B, 3, h, w]
    if all("global_crops_fh" in s[0] for s in samples_list):
        n_fh_local = len(samples_list[0][0]["local_crops_fh"])
        out["global_crops_fh"] = torch.stack(
            [s[0]["global_crops_fh"][i] for i in range(n_global_crops) for s in samples_list]
        )
        out["local_crops_fh"] = torch.stack(
            [s[0]["local_crops_fh"][i] for i in range(n_fh_local) for s in samples_list]
        )
    # Peak-phase teacher crops (dinov3/train/pk_distill.py), crop-major like the global crops: [2B, 3, H, W]
    if all("global_crops_pk" in s[0] for s in samples_list):
        for k in ("global_crops_pk", "global_crops_pk_neg"):
            out[k] = torch.stack([s[0][k][i] for i in range(n_global_crops) for s in samples_list])
    return out


# def get_batch_subset(collated_data_batch, target_bs):
def get_batch_subset(collated_data_batch, divide_by):
    old_bs = collated_data_batch["collated_global_crops"].shape[0] // 2
    target_bs = (old_bs + divide_by - 1) // divide_by
    collated_global_crops = (
        collated_data_batch["collated_global_crops"].unflatten(0, (2, old_bs)).narrow(1, 0, target_bs).flatten(0, 1)
    )
    collated_local_crops = (
        collated_data_batch["collated_local_crops"].unflatten(0, (-1, old_bs)).narrow(1, 0, target_bs).flatten(0, 1)
    )

    masks_old_bs = collated_data_batch["collated_masks"].shape[0] // 2
    masks_target_bs = masks_old_bs // divide_by
    collated_masks = (
        collated_data_batch["collated_masks"]
        .unflatten(0, (2, masks_old_bs))
        .narrow(1, 0, masks_target_bs)
        .flatten(0, 1)
    )
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    while mask_indices_list.shape[0] == 0:
        _unbind = list(collated_data_batch["collated_masks"].unbind(0))
        random.shuffle(_unbind)
        _bind = torch.stack(_unbind, dim=0)
        collated_masks = _bind.unflatten(0, (2, masks_old_bs)).narrow(1, 0, masks_target_bs).flatten(0, 1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()

    masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
    upperbound = collated_data_batch["upperbound"]

    new_batch = {
        "collated_global_crops": collated_global_crops,
        "collated_local_crops": collated_local_crops,
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long),
    }

    if "global_batch_size" in collated_data_batch.keys():
        new_batch["global_batch_size"] = collated_data_batch["global_batch_size"] // divide_by

    if "sample_indices" in collated_data_batch.keys():
        new_batch["sample_indices"] = collated_data_batch["sample_indices"][:target_bs]
    if "sample_targets" in collated_data_batch.keys():
        new_batch["sample_targets"] = collated_data_batch["sample_targets"][:target_bs]

    return new_batch
