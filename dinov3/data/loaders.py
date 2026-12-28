# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from enum import Enum
from typing import Any, Callable, List, Optional, TypeVar

import torch
from torch.utils.data import Sampler

from dinov3.data.datasets.multivariate.ucr_delay_embedding import UCRDelayEmbedding

from .datasets import ADE20K, NYU, CocoCaptions, ImageNet, ImageNet22k
from .samplers import (
    BalancedDistributedSampler,
    BalancedEpochSampler,
    EpochSampler,
    InfiniteSampler,
    ShardedInfiniteSampler,
)

logger = logging.getLogger("dinov3")


class SamplerType(Enum):
    DISTRIBUTED = 0
    EPOCH = 1
    INFINITE = 2
    SHARDED_INFINITE = 3
    SHARDED_INFINITE_NEW = 4
    BALANCED_EPOCH = 5
    BALANCED_DISTRIBUTED = 6


def _make_bool_str(b: bool) -> str:
    return "yes" if b else "no"


def _make_sample_transform(
    image_transform: Optional[Callable] = None,
    target_transform: Optional[Callable] = None,
):
    def transform(sample):
        image, target = sample
        if image_transform is not None:
            image = image_transform(image)
        if target_transform is not None:
            target = target_transform(target)
        return image, target

    return transform


def _parse_dataset_str(dataset_str: str):
    tokens = dataset_str.split(":")

    name = tokens[0]
    kwargs = {}

    for token in tokens[1:]:
        key, value = token.split("=")
        assert key in (
            "root",
            "extra",
            "split",
            "base_height",
            "base_width",
            "embed_ratio",
            "embed_lmin",
            "embed_lmax",
            "image_mode",
            "morlet_w0",
            "morlet_channels",
            "scale_mode",
            "magnitude_band",
            "magnitude_band_patches",
            "scale_spacing",
            "scale_hybrid_alpha",
            "magnitude_power",
            "phase_power",
            "magnitude_power_lo",
            "magnitude_power_hi",
            "soft_norm_alpha",
            "soft_norm_ref",
            "window_prob",
            "window_frac_min",
            "window_frac_max",
            "spectrum_rows",
            "waveform_rows",
            "wrap_prob",
            "wrap_samples",
            "wrap_max_rows",
            "window_view_prob",
            "window_view_len",
            "line_view_prob",
            "line_interp",
            "window_interp",
            "plain_line_crops",
            "window_ds",
            "amp_jitter",
            "pk_teacher",
        )
        kwargs[key] = value

    if name == "ImageNet":
        class_ = ImageNet
        if "split" in kwargs:
            kwargs["split"] = ImageNet.Split[kwargs["split"]]
    elif name == "ImageNet22k":
        class_ = ImageNet22k
    elif name == "ADE20K":
        class_ = ADE20K
        if "split" in kwargs:
            kwargs["split"] = ADE20K.Split[kwargs["split"]]
    elif name == "CocoCaptions":
        class_ = CocoCaptions
        if "split" in kwargs:
            kwargs["split"] = CocoCaptions.Split[kwargs["split"]]
    elif name == "NYU":
        class_ = NYU
        if "split" in kwargs:
            kwargs["split"] = NYU.Split[kwargs["split"]]
    elif name == "UCRDelayEmbedding":
        class_ = UCRDelayEmbedding
        if "split" in kwargs:
            kwargs["split"] = UCRDelayEmbedding.Split[kwargs["split"]]
        if "base_height" in kwargs:
            kwargs["base_height"] = int(kwargs["base_height"])
        if "base_width" in kwargs:
            kwargs["base_width"] = int(kwargs["base_width"])
        if "embed_ratio" in kwargs:
            kwargs["embed_ratio"] = float(kwargs["embed_ratio"])
        if "embed_lmin" in kwargs:
            kwargs["embed_lmin"] = int(kwargs["embed_lmin"])
        if "embed_lmax" in kwargs:
            kwargs["embed_lmax"] = int(kwargs["embed_lmax"])
        if "morlet_w0" in kwargs:
            kwargs["morlet_w0"] = float(kwargs["morlet_w0"])
        if "magnitude_band" in kwargs:
            kwargs["magnitude_band"] = int(kwargs["magnitude_band"])
        if "spectrum_rows" in kwargs:
            kwargs["spectrum_rows"] = int(kwargs["spectrum_rows"])
        if "waveform_rows" in kwargs:
            kwargs["waveform_rows"] = int(kwargs["waveform_rows"])
        if "wrap_prob" in kwargs:
            kwargs["wrap_prob"] = float(kwargs["wrap_prob"])
        if "plain_line_crops" in kwargs:
            kwargs["plain_line_crops"] = str(kwargs["plain_line_crops"]).lower() in ("1", "true", "yes")
        if "window_ds" in kwargs:
            kwargs["window_ds"] = str(kwargs["window_ds"]).lower() in ("1", "true", "yes")
        for _k in ("window_view_prob", "line_view_prob", "amp_jitter"):
            if _k in kwargs:
                kwargs[_k] = float(kwargs[_k])
        for _k in ("wrap_samples", "wrap_max_rows", "window_view_len"):
            if _k in kwargs:
                kwargs[_k] = int(kwargs[_k])
        if "magnitude_band_patches" in kwargs:
            kwargs["magnitude_band_patches"] = int(kwargs["magnitude_band_patches"])
        for _k in (
            "soft_norm_alpha",
            "soft_norm_ref",
            "scale_hybrid_alpha",
            "magnitude_power",
            "phase_power",
            "magnitude_power_lo",
            "magnitude_power_hi",
            "window_prob",
            "window_frac_min",
            "window_frac_max",
        ):
            if _k in kwargs:
                kwargs[_k] = float(kwargs[_k])
    else:
        raise ValueError(f'Unsupported dataset "{name}"')

    return class_, kwargs


def make_dataset(
    *,
    dataset_str: str,
    transform: Optional[Callable] = None,
    target_transform: Optional[Callable] = None,
    transforms: Optional[Callable] = None,
):
    """
    Creates a dataset with the specified parameters.

    Args:
        dataset_str: A dataset string description (e.g. ImageNet:split=TRAIN).
        transform: A transform to apply to images.
        target_transform: A transform to apply to targets.
        transforms: A transform to apply to both images and targets.

    Returns:
        The created dataset.
    """
    logger.info(f'using dataset: "{dataset_str}"')

    class_, kwargs = _parse_dataset_str(dataset_str)
    dataset = class_(transform=transform, target_transform=target_transform, transforms=transforms, **kwargs)

    logger.info(f"# of dataset samples: {len(dataset):,d}")

    # Aggregated datasets do not expose (yet) these attributes, so add them.
    if not hasattr(dataset, "transform"):
        dataset.transform = transform
    if not hasattr(dataset, "target_transform"):
        dataset.target_transform = target_transform
    if not hasattr(dataset, "transforms"):
        dataset.transforms = transforms

    return dataset


def _make_sampler(
    *,
    dataset,
    type: Optional[SamplerType] = None,
    shuffle: bool = False,
    seed: int = 0,
    size: int = -1,
    advance: int = 0,
    balance_power: float = 0.5,
    replacement: bool = True,
) -> Optional[Sampler]:
    sample_count = len(dataset)

    if type == SamplerType.INFINITE:
        logger.info("sampler: infinite")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        return InfiniteSampler(
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
        )
    elif type in (SamplerType.SHARDED_INFINITE, SamplerType.SHARDED_INFINITE_NEW):
        logger.info("sampler: sharded infinite")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        use_new_shuffle_tensor_slice = type == SamplerType.SHARDED_INFINITE_NEW
        return ShardedInfiniteSampler(
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
            use_new_shuffle_tensor_slice=use_new_shuffle_tensor_slice,
        )
    elif type == SamplerType.EPOCH:
        logger.info("sampler: epoch")
        if advance > 0:
            raise NotImplementedError("sampler advance > 0 is not supported")
        size = size if size > 0 else sample_count
        logger.info(f"# of samples / epoch: {size:,d}")
        return EpochSampler(
            size=size,
            sample_count=sample_count,
            shuffle=shuffle,
            seed=seed,
        )
    elif type == SamplerType.DISTRIBUTED:
        logger.info("sampler: distributed")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        if advance > 0:
            raise ValueError("sampler advance > 0 is invalid")
        return torch.utils.data.DistributedSampler(
            dataset=dataset,
            shuffle=shuffle,
            seed=seed,
            drop_last=False,
        )
    elif type == SamplerType.BALANCED_EPOCH:
        logger.info("sampler: balanced epoch")
        if advance > 0:
            # `start` must stay rank-based for correct per-GPU sharding; mid-epoch
            # resume is not supported, so the interrupted epoch restarts instead.
            logger.warning("BalancedEpochSampler does not support advance > 0; restarting the epoch")
        # size is interpreted as epoch size when > 0, else full dataset
        return BalancedEpochSampler(dataset=dataset, size=size, shuffle=shuffle, seed=seed, start=None, step=None)
    elif type == SamplerType.BALANCED_DISTRIBUTED:
        logger.info("sampler: balanced distributed")
        if size > 0:
            raise ValueError("sampler size > 0 is invalid")
        return BalancedDistributedSampler(
            dataset=dataset,
            shuffle=shuffle,
            seed=seed,
            advance=advance,
            power=balance_power,
            replacement=replacement,
        )

    logger.info("sampler: none")
    return None


T = TypeVar("T")


def make_data_loader(
    *,
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    seed: int = 0,
    sampler_type: Optional[SamplerType] = SamplerType.INFINITE,
    sampler_size: int = -1,
    sampler_advance: int = 0,
    sampler_balance_power: float = 0.5,
    sampler_replacement: bool = True,
    drop_last: bool = True,
    persistent_workers: bool = False,
    collate_fn: Optional[Callable[[List[T]], Any]] = None,
    worker_init_fn: Optional[Callable[[List[T]], Any]] = None,
):
    """
    Creates a data loader with the specified parameters.

    Args:
        dataset: A dataset (third party, LaViDa or WebDataset).
        batch_size: The size of batches to generate.
        num_workers: The number of workers to use.
        shuffle: Whether to shuffle samples.
        seed: The random seed to use.
        sampler_type: Which sampler to use: EPOCH, INFINITE, SHARDED_INFINITE, SHARDED_INFINITE_NEW,
            BALANCED_DISTRIBUTED, DISTRIBUTED or None.
        sampler_size: The number of images per epoch (when applicable) or -1 for the entire dataset.
        sampler_advance: How many samples to skip (when applicable).
        drop_last: Whether the last non-full batch of data should be dropped.
        persistent_workers: maintain the workers Dataset instances alive after a dataset has been consumed once.
        collate_fn: Function that performs batch collation
        worker_init_fn: Optional init function for each dataloader worker.
    """

    sampler = _make_sampler(
        dataset=dataset,
        type=sampler_type,
        shuffle=shuffle,
        seed=seed,
        size=sampler_size,
        advance=sampler_advance,
        balance_power=sampler_balance_power,
        replacement=sampler_replacement,
    )

    logger.info("using PyTorch data loader")
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
        worker_init_fn=worker_init_fn,
    )

    try:
        logger.info(f"# of batches: {len(data_loader):,d}")
    except TypeError:  # data loader has no length
        logger.info("infinite data loader")
    return data_loader
