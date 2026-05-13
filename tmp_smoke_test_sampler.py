import sys
import types
import numpy as np

# Provide a lightweight fake `torch` module so we can smoke-test samplers
# in environments where PyTorch isn't installed.
fake_torch = types.ModuleType("torch")

class Generator:
    def __init__(self):
        self._seed = 0

    def manual_seed(self, s):
        self._seed = int(s)
        return self

def randperm(n, dtype=None, generator=None):
    seed = getattr(generator, "_seed", None)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).astype(np.int64)

    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def tolist(self):
            return self._arr.tolist()

    return FakeTensor(perm)

fake_torch.Generator = Generator
fake_torch.randperm = randperm
fake_torch.int64 = np.int64
fake_torch.int32 = np.int32
fake_torch.double = np.float64
fake_torch.Tensor = object

sys.modules["torch"] = fake_torch

# Load samplers.py directly to avoid importing the whole dinov3.data package
import importlib.util
from pathlib import Path

samplers_path = Path("/home/yanivgra/dinov3/dinov3/data/samplers.py")
spec = importlib.util.spec_from_file_location("dinov3.data.samplers", str(samplers_path))
samplers_mod = importlib.util.module_from_spec(spec)
sys.modules["dinov3.data.samplers"] = samplers_mod

# Provide minimal torch.utils.data.sampler.Sampler stub so samplers.py imports succeed
import types as _types
torch_utils = _types.ModuleType("torch.utils")
torch_utils_data = _types.ModuleType("torch.utils.data")
torch_utils_data_sampler = _types.ModuleType("torch.utils.data.sampler")

class _StubSampler:
    pass

torch_utils_data_sampler.Sampler = _StubSampler
torch_utils_data.sampler = torch_utils_data_sampler
torch_utils.data = torch_utils_data
fake_torch.utils = torch_utils

sys.modules["torch.utils"] = torch_utils
sys.modules["torch.utils.data"] = torch_utils_data
sys.modules["torch.utils.data.sampler"] = torch_utils_data_sampler

# Stub minimal dinov3.distributed to avoid importing real torch.distributed in the repo
dist_mod = _types.ModuleType("dinov3.distributed")
def _stub_get_rank():
    return 0

def _stub_get_world_size():
    return 1

dist_mod.get_rank = _stub_get_rank
dist_mod.get_world_size = _stub_get_world_size
sys.modules["dinov3.distributed"] = dist_mod

spec.loader.exec_module(samplers_mod)
BalancedEpochSampler = samplers_mod.BalancedEpochSampler


class FakeDataset:
    def __init__(self, index_map):
        self._index_map = index_map
    def __len__(self):
        return len(self._index_map)
    def __getitem__(self, idx):
        return idx

# Build a fake aggregated dataset with 3 underlying datasets of different sizes
index_map = []
# dataset 0: 3 samples
index_map += [(0, i, 0) for i in range(3)]
# dataset 1: 6 samples
index_map += [(1, i, 0) for i in range(6)]
# dataset 2: 1 sample
index_map += [(2, i, 0) for i in range(1)]

fake = FakeDataset(index_map=index_map)

print('Total samples in fake dataset:', len(fake))

sampler = BalancedEpochSampler(dataset=fake, size=8, shuffle=True, seed=123, verbose=True)

for epoch in range(2):
    sampler.set_epoch(epoch)
    indices = list(iter(sampler))
    print(f"Epoch {epoch} -> #indices: {len(indices)} unique: {len(set(indices))}")
    # compute counts per underlying dataset
    counts = {}
    for idx in indices:
        ds = fake._index_map[idx][0]
        counts[ds] = counts.get(ds, 0) + 1
    print(' counts per dataset:', counts)

# Also test that sampling without replacement holds within the epoch per underlying dataset
for epoch in range(1):
    sampler.set_epoch(epoch)
    indices = list(iter(sampler))
    ds0 = [i for i in indices if fake._index_map[i][0] == 0]
    ds1 = [i for i in indices if fake._index_map[i][0] == 1]
    ds2 = [i for i in indices if fake._index_map[i][0] == 2]
    print('per-dataset sizes:', len(ds0), len(ds1), len(ds2))
    print('duplicates ds0:', len(set(ds0)) != len(ds0))
    print('duplicates ds1:', len(set(ds1)) != len(ds1))
    print('duplicates ds2:', len(set(ds2)) != len(ds2))
