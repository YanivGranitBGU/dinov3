# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import itertools
from collections import Counter
import warnings
from typing import Any, Optional
import logging

import numpy as np
import torch
from torch.utils.data.sampler import Sampler

from dinov3.distributed import get_rank, get_world_size

logger = logging.getLogger("dinov3")


class EpochSampler(Sampler):
    def __init__(
        self,
        *,
        size: int,
        sample_count: int,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
    ):
        self._size = size
        self._sample_count = sample_count
        self._shuffle = shuffle
        self._seed = seed
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._epoch = 0

    def __iter__(self):
        count = (self._size + self._sample_count - 1) // self._sample_count
        tiled_indices = np.tile(np.arange(self._sample_count), count)
        if self._shuffle:
            seed = self._seed * self._epoch if self._seed != 0 else self._epoch
            rng = np.random.default_rng(seed)
            iterable = rng.choice(tiled_indices, self._size, replace=False)
        else:
            iterable = tiled_indices[: self._size]

        yield from itertools.islice(iterable, self._start, None, self._step)

    def __len__(self):
        return (self._size - self._start + self._step - 1) // self._step

    def set_epoch(self, epoch):
        self._epoch = epoch


def _get_numpy_dtype(size: int) -> Any:
    return np.int32 if size <= 2**31 else np.int64


def _get_torch_dtype(size: int) -> Any:
    return torch.int32 if size <= 2**31 else torch.int64


def _generate_randperm_indices(*, size: int, generator: torch.Generator):
    """Generate the indices of a random permutation."""
    dtype = _get_torch_dtype(size)
    # This is actually matching PyTorch's CPU implementation, see: https://github.com/pytorch/pytorch/blob/master/aten/src/ATen/native/TensorFactories.cpp#L900-L921
    perm = torch.arange(size, dtype=dtype)
    for i in range(size):
        j = torch.randint(i, size, size=(1,), generator=generator).item()

        # Always swap even if no-op
        value = perm[j].item()
        perm[j] = perm[i].item()
        perm[i] = value
        yield value


class InfiniteSampler(Sampler):
    def __init__(
        self,
        *,
        sample_count: int,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
        advance: int = 0,
    ):
        self._sample_count = sample_count
        self._seed = seed
        self._shuffle = shuffle
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._advance = advance

    def __iter__(self):
        if self._shuffle:
            iterator = self._shuffled_iterator()
        else:
            iterator = self._iterator()

        yield from itertools.islice(iterator, self._advance, None)

    def _iterator(self):
        assert not self._shuffle

        while True:
            iterable = range(self._sample_count)
            yield from itertools.islice(iterable, self._start, None, self._step)

    def _shuffled_iterator(self):
        assert self._shuffle

        # Instantiate a generator here (rather than in the ctor) to keep the class
        # picklable (requirement of mp.spawn)
        generator = torch.Generator().manual_seed(self._seed)

        while True:
            iterable = _generate_randperm_indices(size=self._sample_count, generator=generator)
            yield from itertools.islice(iterable, self._start, None, self._step)


class BalancedDistributedSampler(Sampler):
    """Weighted distributed sampler for datasets that expose ``_index_map``.

    This sampler balances underlying datasets, not classes. It samples with
    replacement, so the balance is probabilistic rather than exact on any given
    pass through the stream. The dataset must expose ``_index_map`` entries of
    the form ``(dataset_idx, sample_idx, channel_idx)``.

    ``power`` (a.k.a. temperature) controls how each underlying dataset's share
    scales with its size: share ∝ count**power. power=1.0 reproduces the
    natural (unbalanced) distribution, power=0.0 gives every dataset an equal
    share, and the default power=0.5 (square-root scaling) is the middle
    ground: large datasets still lead, small ones stay visible without heavy
    repetition.
    """

    def __init__(
        self,
        *,
        dataset,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
        advance: int = 0,
        power: float = 0.5,
        replacement: bool = True,
    ):
        if not hasattr(dataset, "_index_map"):
            raise ValueError("BalancedDistributedSampler requires dataset._index_map")

        self._sample_count = len(dataset)
        self._seed = seed
        self._shuffle = shuffle
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._advance = advance
        self._epoch = 0
        self._replacement = bool(replacement)

        dataset_indices = [triplet[0] for triplet in dataset._index_map]
        if not dataset_indices:
            raise ValueError("BalancedDistributedSampler requires a non-empty dataset._index_map")

        counts = Counter(dataset_indices)
        # Per-item weight count**(power-1) makes each dataset's total share ∝ count**power.
        self._weights = torch.tensor(
            [counts[dataset_idx] ** (power - 1.0) for dataset_idx in dataset_indices], dtype=torch.double
        )

        if get_rank() == 0:
            names = getattr(dataset, "_datasets", None)
            shares = {ds: counts[ds] ** power for ds in sorted(counts)}
            total = sum(shares.values())
            summary = {(names[ds] if names else ds): f"{100.0 * share / total:.1f}%" for ds, share in shares.items()}
            logger.info(f"[BalancedDistributedSampler] power={power} expected shares: {summary}")

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __iter__(self):
        # Reseed per epoch: the training loop re-creates the iterator each
        # epoch, so without this every epoch would draw the same sequence.
        generator = torch.Generator().manual_seed(self._seed + self._epoch)

        uniform = bool(torch.allclose(self._weights, self._weights[0].expand_as(self._weights)))

        def draw_pass():
            """One block of `_sample_count` indices.

            replacement=True (default): an i.i.d. draw, so a block repeats some
            series and omits others -- over k draws the expected unique coverage
            is N(1 - exp(-k/N)).
            replacement=False: a permutation of the whole corpus instead, so a
            block visits every series exactly once before any repeats. Consecutive
            blocks are independent permutations, i.e. the corpus is re-shuffled
            and swept again. With a single underlying dataset the weights are
            uniform and randperm is both equivalent and much faster than
            multinomial on ~2M categories.
            """
            if self._replacement:
                return torch.multinomial(self._weights, self._sample_count, replacement=True, generator=generator)
            if uniform:
                return torch.randperm(self._sample_count, generator=generator)
            return torch.multinomial(self._weights, self._sample_count, replacement=False, generator=generator)

        def iterator():
            while True:
                sampled_indices = draw_pass().tolist()
                yield from itertools.islice(sampled_indices, self._start, None, self._step)

        yield from itertools.islice(iterator(), self._advance, None)


class BalancedEpochSampler(Sampler):
    """Balanced sampler that constructs one epoch of indices without replacement.

    It attempts to distribute the epoch budget evenly across underlying datasets
    (as identified by ``dataset._index_map``), capping allocations at each
    dataset's available size. The resulting epoch contains no repeated indices.
    """

    def __init__(
        self,
        *,
        dataset,
        size: int = -1,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
        verbose: bool = False,
    ):
        if not hasattr(dataset, "_index_map"):
            raise ValueError("BalancedEpochSampler requires dataset._index_map")

        self._dataset = dataset
        self._sample_count = len(dataset)
        self._size = size if size > 0 else self._sample_count
        self._seed = seed
        self._shuffle = shuffle
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._epoch = 0
        self._verbose = bool(verbose)

        # Precompute index lists per underlying dataset
        self._indices_per_dataset = {}
        for idx, triplet in enumerate(dataset._index_map):
            ds = triplet[0]
            self._indices_per_dataset.setdefault(ds, []).append(idx)

    def __iter__(self):
        # Deterministic per-epoch generator
        generator = torch.Generator().manual_seed(self._seed + self._epoch)

        counts = {ds: len(idxs) for ds, idxs in self._indices_per_dataset.items()}
        dataset_list = sorted(counts.keys())
        n = len(dataset_list)
        # Base allocation per dataset
        base = self._size // n
        alloc = {ds: min(counts[ds], base) for ds in dataset_list}
        remaining = self._size - sum(alloc.values())

        # Distribute remaining fairly, respecting dataset capacities
        i = 0
        while remaining > 0:
            ds = dataset_list[i % n]
            if alloc[ds] < counts[ds]:
                alloc[ds] += 1
                remaining -= 1
            i += 1

        # Collect selected indices without replacement per dataset
        selected = []
        for ds in dataset_list:
            idxs = list(self._indices_per_dataset[ds])
            if self._shuffle:
                # shuffle in-place using the torch generator
                perm = torch.randperm(len(idxs), generator=generator).tolist()
                idxs = [idxs[i] for i in perm]
            take = min(alloc[ds], len(idxs))
            selected.extend(idxs[:take])

        if self._shuffle:
            # Shuffle the combined epoch indices as well
            perm = torch.randperm(len(selected), generator=generator).tolist()
            selected = [selected[i] for i in perm]

        # Optionally log how many samples were taken from each underlying dataset
        if self._verbose and get_rank() == 0:
            # Map selected indices back to dataset ids
            counts = Counter(self._dataset._index_map[idx][0] for idx in selected)
            logger.info(
                "[BalancedEpochSampler] epoch=%d requested=%d alloc=%s actual_counts=%s",
                self._epoch,
                self._size,
                alloc,
                dict(counts),
            )

        # Yield only the slice for this rank
        yield from itertools.islice(selected, self._start, None, self._step)

    def __len__(self):
        return (self._size - self._start + self._step - 1) // self._step

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)


# The following function is somewhat equivalent to _new_shuffle_tensor_slice below,
# but avoids a full in-place random permutation generation.
def _shuffle_tensor_slice(
    *, tensor: torch.Tensor, start: int = 0, step: int = 1, generator: torch.Generator
) -> np.ndarray:
    stop = len(tensor)
    count = stop // step
    drop_count = stop - step * count
    if drop_count:
        warnings.warn(f"# of dropped samples: {drop_count}", stacklevel=1)

    dtype = _get_numpy_dtype(stop)
    result = np.empty(count, dtype=dtype)

    for i in range(count):
        j = torch.randint(0, i + 1, size=(1,), generator=generator).item() if i > 0 else 0

        result[i] = result[j]
        result[j] = tensor[start + i * step].item()

    return result


def _new_shuffle_tensor_slice(
    *, tensor: torch.Tensor, start: int = 0, step: int = 1, generator: torch.Generator
) -> np.ndarray:
    stop = len(tensor)
    count = stop // step
    dtype = torch.int64  # Needed for using randperm result as indices
    count = stop // step
    drop_count = stop - step * count
    if drop_count:
        warnings.warn(f"# of dropped samples: {drop_count}", stacklevel=1)
    indices = torch.randperm(count, dtype=dtype, generator=generator)
    return tensor[start::step][indices].numpy()


def _make_seed(seed: int, start: int, iter_count: int) -> int:
    # NOTE: Tried a few variants (including iter_count << 32), this one worked best.
    return seed + start + (iter_count << 24)


class ShardedInfiniteSampler(Sampler):
    def __init__(
        self,
        *,
        sample_count: int,
        shuffle: bool = False,
        seed: int = 0,
        start: Optional[int] = None,
        step: Optional[int] = None,
        advance: int = 0,
        use_new_shuffle_tensor_slice: bool = False,
    ):
        self._sample_count = sample_count
        self._seed = seed
        self._shuffle = shuffle
        self._start = get_rank() if start is None else start
        self._step = get_world_size() if step is None else step
        self._advance = advance
        self._iter_count = 0
        self._shuffle_tensor_slice_fn = (
            _new_shuffle_tensor_slice if use_new_shuffle_tensor_slice else _shuffle_tensor_slice
        )

    def __iter__(self):
        iter_count = self._advance // self._sample_count
        if iter_count > 0:
            self._advance -= iter_count * self._sample_count
            self._iter_count += iter_count

        if self._shuffle:
            iterator = self._shuffled_iterator()
        else:
            iterator = self._iterator()

        yield from itertools.islice(iterator, self._advance, None)

    def _iterator(self):
        assert not self._shuffle

        while True:
            iterable = range(self._sample_count)
            yield from itertools.islice(iterable, self._start, None, self._step)

    def _shuffled_iterator(self):
        assert self._shuffle

        # Instantiate a generator here (rather than in the ctor) to be keep the class
        # picklable (requirement of mp.spawn)
        generator = torch.Generator()

        # Always shuffle everything first
        generator.manual_seed(self._seed)
        dtype = _get_torch_dtype(self._sample_count)
        perm = torch.randperm(self._sample_count, dtype=dtype, generator=generator)

        while True:
            # Re-seed on each iteration to allow skipping whole permutations
            seed = _make_seed(self._seed, self._start, self._iter_count)
            generator.manual_seed(seed)

            iterable = self._shuffle_tensor_slice_fn(
                tensor=perm, start=self._start, step=self._step, generator=generator
            )
            yield from iterable
            self._iter_count += 1
