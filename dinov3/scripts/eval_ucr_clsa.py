import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as pth_transforms

from dinov3.hub.backbones import (
    Weights as DinoV3Weights,
    dinov3_vitb16,
    dinov3_vitl16,
    dinov3_vits16,
)


def bool_flag(s):
    if isinstance(s, bool):
        return s
    s = s.lower()
    if s in {"true", "1", "yes", "y", "on"}:
        return True
    if s in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {s}")


def _log(enabled: bool, msg: str) -> None:
    if enabled:
        print(msg, flush=True)


def _sanitize_tag(text: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in text)


def _result_filename(args) -> str:
    if args.result_filename:
        return args.result_filename
    mode = (
        "linearfinetune"
        if args.linear_finetune
        else ("zeroshot_bestperm" if args.search_label_permutations else "zeroshot")
    )
    dataset_tag = "all" if args.dataset.lower() == "all" else _sanitize_tag(args.dataset)
    checkpoint_tag = _sanitize_tag(args.checkpoint_tag) if args.checkpoint_tag else "checkpoint"
    return f"eval_ucr_clsa_results_{dataset_tag}_{mode}_{checkpoint_tag}.json"


def _dataset_split_meta(pt_path: str) -> Tuple[int, int]:
    data = torch.load(pt_path, map_location="cpu")
    if "samples" not in data:
        raise ValueError(f"Unsupported dataset format in {pt_path}: missing 'samples'")
    samples = data["samples"]
    if samples.ndim != 3:
        raise ValueError(f"Expected samples shape [N,C,L] in {pt_path}, got {tuple(samples.shape)}")
    n_from_samples = int(samples.shape[0])
    seq_len = int(samples.shape[2])

    if "labels" in data:
        n = int(data["labels"].shape[0])
        if n != n_from_samples:
            n = n_from_samples
    else:
        n = n_from_samples
    return n, seq_len


def _dataset_num_channels(pt_path: str) -> int:
    data = torch.load(pt_path, map_location="cpu")
    if "samples" not in data:
        raise ValueError(f"Unsupported dataset format in {pt_path}: missing 'samples'")
    samples = data["samples"]
    if samples.ndim != 3:
        raise ValueError(f"Expected samples shape [N,C,L] in {pt_path}, got {tuple(samples.shape)}")
    return int(samples.shape[1])


def clean_series(x: np.ndarray) -> np.ndarray:
    """Strip non-finite padding from the ends and interpolate interior gaps.

    Mirrors UCRDelayEmbedding.clean_series used at training time -- keep the two
    in sync, or eval renders test series differently than the model was trained.

    UCR stores variable-length problems padded to a common width with NaN (the
    gesture/PLAID sets are 48-76% padding), and a few sets (DodgerLoop*,
    MelbournePedestrian) carry genuinely missing sensor readings mid-series.
    Both must be removed before rendering: the Morlet transform is FFT-based, so
    a single NaN makes *every* coefficient NaN and the scalogram collapses to a
    uniform image.

    Ends are trimmed (recovering the true series length) while interior gaps are
    linearly interpolated -- dropping interior samples instead would splice
    across a time gap and inject a spurious discontinuity into the scalogram.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros(0, dtype=np.float64)
    first = int(finite.argmax())
    last = finite.size - int(finite[::-1].argmax())
    x, finite = x[first:last], finite[first:last]
    if not finite.all():
        idx = np.arange(x.size, dtype=np.float64)
        x = np.interp(idx, idx[finite], x[finite])
    return x


def _nan_safe_channel_range(samples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel (min, max) over [N, C, L], ignoring NaN padding.

    torch's amin/amax propagate NaN, which would return NaN for every padded
    dataset and silently disable the per-channel range normalization downstream
    (`vmax > vmin` is False when both are NaN).
    """
    arr = samples.float().numpy()
    mins = torch.from_numpy(np.nanmin(arr, axis=(0, 2)).astype(np.float32))
    maxs = torch.from_numpy(np.nanmax(arr, axis=(0, 2)).astype(np.float32))
    return mins, maxs


def _dataset_has_nan_or_inf(pt_path: str) -> Tuple[bool, bool]:
    data = torch.load(pt_path, map_location="cpu")
    if "samples" not in data:
        raise ValueError(f"Unsupported dataset format in {pt_path}: missing 'samples'")
    samples = data["samples"].float()
    has_nan = bool(torch.isnan(samples).any().item())
    has_inf = bool(torch.isinf(samples).any().item())
    return has_nan, has_inf


class UCRCLSAImageDataset(Dataset):
    def __init__(
        self,
        pt_path: str,
        transform=None,
        channel_mins: Optional[torch.Tensor] = None,
        channel_maxs: Optional[torch.Tensor] = None,
        base_height: int = 256,
        base_width: int = 256,
        embed_ratio: float = 0.6,
        embed_lmin: int = 48,
        embed_lmax: int = 192,
        image_mode: str = "delay",
        morlet_w0: float = 6.0,
    ) -> None:
        data = torch.load(pt_path, map_location="cpu")
        self.samples = data["samples"].float()
        self.labels = data["labels"].long()
        self.transform = transform

        if self.samples.ndim != 3:
            raise ValueError(f"Expected samples shape [N, C, L], got {tuple(self.samples.shape)}")

        if channel_mins is None or channel_maxs is None:
            mins, maxs = _nan_safe_channel_range(self.samples)
            self.channel_mins = mins
            self.channel_maxs = maxs
        else:
            self.channel_mins = channel_mins
            self.channel_maxs = channel_maxs

        self._base_height = int(base_height)
        self._base_width = int(base_width)
        self._embed_ratio = float(embed_ratio)
        self._embed_lmin = int(embed_lmin)
        self._embed_lmax = int(embed_lmax)

        # Must match the representation the checkpoint was TRAINED with, or eval renders
        # test series in a different image space than the model ever saw. See the
        # matching UCRDelayEmbedding dataset used during training.
        image_mode = str(image_mode).lower()
        if image_mode not in ("delay", "morlet"):
            raise ValueError(f"image_mode must be 'delay' or 'morlet', got {image_mode!r}")
        self._image_mode = image_mode
        self._morlet_w0 = float(morlet_w0)

    def __len__(self) -> int:
        return self.samples.shape[0]

    def _delay_embed_2d(self, x: np.ndarray, height: int, width: int) -> np.ndarray:
        if x.ndim != 1:
            raise ValueError(f"Expected 1D time-series for delay embedding, got shape {x.shape}")
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}")

        if x.size == 0:
            x = np.zeros(height, dtype=np.float32)

        length = int(x.size)
        raw_l = int(math.floor(self._embed_ratio * length))
        l = min(self._embed_lmax, max(self._embed_lmin, raw_l))
        l = max(1, min(l, length))

        max_start = max(0, length - l)
        delay = (max_start / float(width - 1)) if width > 1 else 0.0

        out = np.empty((height, width), dtype=np.float32)
        for col in range(width):
            start = int(round(col * delay))
            if start > max_start:
                start = max_start

            window = x[start : start + l]
            if l == height:
                out[:, col] = window
            elif l == 1:
                out[:, col] = window[0]
            else:
                src = np.linspace(0.0, 1.0, num=l, dtype=np.float32)
                dst = np.linspace(0.0, 1.0, num=height, dtype=np.float32)
                out[:, col] = np.interp(dst, src, window).astype(np.float32)
        return out

    def _morlet_scalogram_2d(self, x: np.ndarray, vmin: float, vmax: float, height: int, width: int) -> np.ndarray:
        """FFT-based Morlet scalogram; mirrors the training-time UCRDelayEmbedding path.

        Rows are `height` geometric scales (low freq at top), columns are time resampled
        to `width`; returns a [0, 1] float array of shape (height, width) for any length.
        The only input pre-processing that matters is dividing by the per-channel range
        (log1p below is not scale-invariant); the vmin shift and [0, 1] clip used by the
        delay renderer are intentionally omitted, since the analytic (omega > 0) filter
        already removes DC and clipping would distort the waveform.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        n = int(x.size)
        if n < 2:
            return np.zeros((height, width), dtype=np.float32)

        if vmax > vmin:
            x = x / (vmax - vmin)

        w0 = self._morlet_w0
        scales = np.geomspace(2.0, max(4.0, float(n)), num=height)
        xf = np.fft.fft(x)
        omega = 2.0 * np.pi * np.fft.fftfreq(n)
        sw = scales[:, None] * omega[None, :]
        norm = (np.pi**-0.25) * np.sqrt(2.0 * np.pi * scales)[:, None]
        psi_hat = norm * np.exp(-0.5 * (sw - w0) ** 2)
        psi_hat = psi_hat * (omega[None, :] > 0.0)
        coeff = np.fft.ifft(xf[None, :] * psi_hat, axis=1)
        power = np.log1p(np.abs(coeff))

        # Fail loudly. A non-finite input makes the whole FFT non-finite, and the
        # pmax > pmin test below would then be False -- returning a uniform image
        # and turning a data bug into plausible-looking accuracy numbers.
        if not np.isfinite(power).all():
            raise ValueError(f"non-finite scalogram for a length-{n} series; input was not passed through clean_series")

        if n != width:
            src = np.linspace(0.0, 1.0, num=n, dtype=np.float64)
            dst = np.linspace(0.0, 1.0, num=width, dtype=np.float64)
            power = np.stack([np.interp(dst, src, row) for row in power])
        pmin, pmax = float(power.min()), float(power.max())
        power = (power - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(power)
        return power[::-1, :].astype(np.float32)

    def _to_pil(self, x: torch.Tensor) -> Image.Image:
        if x.ndim != 2:
            raise ValueError(f"Expected sample shape [C, L], got {tuple(x.shape)}")
        num_channels = int(x.shape[0])
        if num_channels not in {1, 3}:
            raise ValueError(
                f"Delay-embedding eval supports C in {{1, 3}}, got C={num_channels}. "
                "Use --only_single_channel true or adapt channel aggregation."
            )

        def _embed_channel(series: torch.Tensor, c_idx: int) -> np.ndarray:
            vmin = float(self.channel_mins[c_idx])
            vmax = float(self.channel_maxs[c_idx])
            # Applied for BOTH modes: NaN padding corrupts a band of the delay image
            # too, and keeping the two renderers on identically preprocessed input is
            # what makes a delay-vs-morlet comparison meaningful.
            x = clean_series(series.numpy())
            if self._image_mode == "morlet":
                # Morlet does its own single normalization (÷range); pass the raw series.
                x2d = self._morlet_scalogram_2d(x, vmin, vmax, self._base_height, self._base_width)
            else:
                if vmax > vmin:
                    x = (x - vmin) / (vmax - vmin)
                else:
                    x = np.zeros_like(x)
                x = np.clip(x, 0.0, 1.0)
                x2d = self._delay_embed_2d(x.astype(np.float32), self._base_height, self._base_width)
            return (x2d * 255.0).astype(np.uint8)

        if num_channels == 1:
            img = _embed_channel(x[0], 0)
            rgb = np.stack([img] * 3, axis=-1)
            return Image.fromarray(rgb)

        rgb = np.stack([_embed_channel(x[c], c) for c in range(3)], axis=-1)
        return Image.fromarray(rgb)

    def __getitem__(self, idx: int):
        x = self.samples[idx]
        y = self.labels[idx]
        img = self._to_pil(x)
        if self.transform is not None:
            img = self.transform(img)
        return img, y


class LinearClassifier(nn.Module):
    def __init__(self, dim: int, num_labels: int):
        super().__init__()
        self.linear = nn.Linear(dim, num_labels)
        self.linear.weight.data.normal_(mean=0.0, std=0.01)
        self.linear.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.view(x.size(0), -1))


def _normalize_checkpoint_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in state_dict.items():
        key = k
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("backbone."):
            key = key[len("backbone.") :]
        cleaned[key] = v
    return cleaned


def _remap_hf_vit_checkpoint_keys(state_dict: Dict[str, torch.Tensor], print_logs: bool) -> Dict[str, torch.Tensor]:
    """
    Map HuggingFace-style ViT keys to this DINOv3 implementation:
    - embeddings.patch_embeddings.* -> patch_embed.proj.*
    - layer.N.* -> blocks.N.*
    - attention.(q|k|v)_proj -> attn.qkv (fused)
    - attention.o_proj -> attn.proj
    - mlp.up_proj/down_proj -> mlp.fc1/fc2
    - layer_scale{1,2}.lambda1 -> ls{1,2}.gamma
    - embeddings.register_tokens -> storage_tokens
    """
    looks_hf = any(k.startswith("layer.0.attention.q_proj.") for k in state_dict) or any(
        k.startswith("embeddings.patch_embeddings.") for k in state_dict
    )
    if not looks_hf:
        return state_dict

    remapped: Dict[str, torch.Tensor] = {}
    qkv_w = defaultdict(dict)
    qkv_b = defaultdict(dict)

    for key, tensor in state_dict.items():
        if key == "embeddings.cls_token":
            remapped["cls_token"] = tensor
            continue
        if key == "embeddings.mask_token":
            remapped["mask_token"] = tensor
            continue
        if key == "embeddings.register_tokens":
            remapped["storage_tokens"] = tensor
            continue
        if key == "embeddings.patch_embeddings.weight":
            remapped["patch_embed.proj.weight"] = tensor
            continue
        if key == "embeddings.patch_embeddings.bias":
            remapped["patch_embed.proj.bias"] = tensor
            continue

        if key.startswith("layer."):
            parts = key.split(".")
            if len(parts) < 4:
                remapped[key] = tensor
                continue

            block_idx = parts[1]
            sub = ".".join(parts[2:])
            prefix = f"blocks.{block_idx}."

            if sub == "attention.q_proj.weight":
                qkv_w[block_idx]["q"] = tensor
                continue
            if sub == "attention.k_proj.weight":
                qkv_w[block_idx]["k"] = tensor
                continue
            if sub == "attention.v_proj.weight":
                qkv_w[block_idx]["v"] = tensor
                continue

            if sub == "attention.q_proj.bias":
                qkv_b[block_idx]["q"] = tensor
                continue
            if sub == "attention.k_proj.bias":
                qkv_b[block_idx]["k"] = tensor
                continue
            if sub == "attention.v_proj.bias":
                qkv_b[block_idx]["v"] = tensor
                continue

            if sub.startswith("attention.o_proj."):
                remapped[prefix + sub.replace("attention.o_proj.", "attn.proj.")] = tensor
                continue
            if sub.startswith("norm1."):
                remapped[prefix + sub] = tensor
                continue
            if sub.startswith("norm2."):
                remapped[prefix + sub] = tensor
                continue
            if sub.startswith("mlp.up_proj."):
                remapped[prefix + sub.replace("mlp.up_proj.", "mlp.fc1.")] = tensor
                continue
            if sub.startswith("mlp.down_proj."):
                remapped[prefix + sub.replace("mlp.down_proj.", "mlp.fc2.")] = tensor
                continue
            if sub == "layer_scale1.lambda1":
                remapped[prefix + "ls1.gamma"] = tensor
                continue
            if sub == "layer_scale2.lambda1":
                remapped[prefix + "ls2.gamma"] = tensor
                continue

        # Keep unmatched keys so they are reported as unexpected in strict=False loading.
        remapped[key] = tensor

    fused_qkv_weight = 0
    fused_qkv_bias = 0
    for block_idx, qkv in qkv_w.items():
        if all(x in qkv for x in ("q", "k", "v")):
            remapped[f"blocks.{block_idx}.attn.qkv.weight"] = torch.cat([qkv["q"], qkv["k"], qkv["v"]], dim=0)
            fused_qkv_weight += 1

    for block_idx, qkv in qkv_b.items():
        if len(qkv) == 0:
            continue
        base = next(iter(qkv.values()))
        zeros = torch.zeros_like(base)
        q = qkv.get("q", zeros)
        k = qkv.get("k", zeros)
        v = qkv.get("v", zeros)
        remapped[f"blocks.{block_idx}.attn.qkv.bias"] = torch.cat([q, k, v], dim=0)
        fused_qkv_bias += 1

    _log(
        print_logs,
        (f"detected HF-style ViT checkpoint; fused_qkv_weights={fused_qkv_weight}, fused_qkv_biases={fused_qkv_bias}"),
    )
    return remapped


def _align_special_token_shapes(
    state_dict: Dict[str, torch.Tensor], model: nn.Module, print_logs: bool
) -> Dict[str, torch.Tensor]:
    """Align known token tensors when source/target schemas use equivalent but different shapes."""
    target_sd = model.state_dict()
    out = dict(state_dict)

    # Common schema gap: HF stores mask_token as [1, 1, D], this model expects [1, D].
    if "mask_token" in out and "mask_token" in target_sd:
        src = out["mask_token"]
        tgt = target_sd["mask_token"]
        if src.shape != tgt.shape:
            if (
                src.ndim == 3
                and src.shape[1] == 1
                and tgt.ndim == 2
                and src.shape[0] == tgt.shape[0]
                and src.shape[2] == tgt.shape[1]
            ):
                out["mask_token"] = src[:, 0, :]
                _log(print_logs, f"aligned mask_token shape: {tuple(src.shape)} -> {tuple(out['mask_token'].shape)}")

    # Defensive alignment for token tensors when only singleton dimensions differ.
    for key in ("cls_token", "storage_tokens"):
        if key in out and key in target_sd and out[key].shape != target_sd[key].shape:
            src = out[key]
            tgt = target_sd[key]
            if src.numel() == tgt.numel():
                out[key] = src.reshape(tgt.shape)
                _log(print_logs, f"aligned {key} shape: {tuple(src.shape)} -> {tuple(out[key].shape)}")

    return out


def _flex_load_state_dict(model: nn.Module, checkpoint_path: str, checkpoint_key: str, print_logs: bool) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    if checkpoint_key and isinstance(ckpt, dict) and checkpoint_key in ckpt:
        state_dict = ckpt[checkpoint_key]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    cleaned = _normalize_checkpoint_keys(state_dict)
    cleaned = _remap_hf_vit_checkpoint_keys(cleaned, print_logs)
    cleaned = _align_special_token_shapes(cleaned, model, print_logs)

    msg = model.load_state_dict(cleaned, strict=False)
    _log(print_logs, f"checkpoint loaded from {checkpoint_path}")
    _log(print_logs, f"missing keys: {len(msg.missing_keys)}, unexpected keys: {len(msg.unexpected_keys)}")
    if print_logs:
        if msg.missing_keys:
            _log(True, "[DEBUG] Missing keys list:")
            for k in msg.missing_keys:
                _log(True, f"  - {k}")
        if msg.unexpected_keys:
            _log(True, "[DEBUG] Unexpected keys list:")
            for k in msg.unexpected_keys:
                _log(True, f"  - {k}")


def _build_backbone(arch: str, checkpoint_path: str, checkpoint_key: str, print_logs: bool) -> nn.Module:
    builders = {
        "dinov3_vits16": dinov3_vits16,
        "dinov3_vitb16": dinov3_vitb16,
        "dinov3_vitl16": dinov3_vitl16,
    }
    if arch not in builders:
        raise ValueError(f"Unsupported arch: {arch}")

    model = builders[arch](pretrained=False)
    if checkpoint_path:
        _flex_load_state_dict(model, checkpoint_path, checkpoint_key, print_logs)
    return model


class _FeatureExtractor(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor):
        backbone = self.backbone.module if hasattr(self.backbone, "module") else self.backbone
        return backbone.forward_features(x)


@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, args, device: torch.device):
    model.eval()
    all_feats = []
    all_labels = []
    total_batches = len(loader)

    if args.print_logs:
        _log(True, f"[features] extracting {total_batches} batches")

    for batch_idx, (inp, target) in enumerate(loader, start=1):
        inp = inp.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if args.print_logs:
            _log(True, f"[features] batch {batch_idx}/{total_batches} forward start")

        out = model(inp)
        cls_token = out["x_norm_clstoken"]

        if args.avgpool_patchtokens:
            patch_mean = out["x_norm_patchtokens"].mean(dim=1)
            feats = torch.cat((cls_token, patch_mean), dim=-1)
        else:
            feats = cls_token

        all_feats.append(feats)
        all_labels.append(target)

        if args.print_logs and (
            batch_idx == 1 or batch_idx == total_batches or batch_idx % max(1, total_batches // 10) == 0
        ):
            _log(True, f"[features] batch {batch_idx}/{total_batches}")

        if args.print_logs:
            _log(True, f"[features] batch {batch_idx}/{total_batches} forward done")

    if args.print_logs:
        _log(True, "[features] done")

    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)


def _accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == target).float().mean().item() * 100.0


def _best_label_permutation_accuracy(
    pred_idx: torch.Tensor,
    target: torch.Tensor,
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
) -> Dict[str, object]:
    pred_idx = pred_idx.detach().cpu().long()
    target = target.detach().cpu().long()
    pred_labels = pred_labels.detach().cpu().long()
    target_labels = target_labels.detach().cpu().long()

    row_index = {int(label.item()): i for i, label in enumerate(pred_labels)}
    col_index = {int(label.item()): i for i, label in enumerate(target_labels)}

    confusion = torch.zeros((len(pred_labels), len(target_labels)), dtype=torch.int64)
    for pred_class, true_label in zip(pred_idx.tolist(), target.tolist()):
        if pred_class in row_index and int(true_label) in col_index:
            confusion[row_index[pred_class], col_index[int(true_label)]] += 1

    cost = (-confusion).numpy()
    row_ind, col_ind = linear_sum_assignment(cost)

    mapping = {int(pred_labels[r].item()): int(target_labels[c].item()) for r, c in zip(row_ind, col_ind)}
    remapped = torch.tensor([mapping.get(int(p), int(p)) for p in pred_idx.tolist()], dtype=target.dtype)
    acc = (remapped == target).float().mean().item() * 100.0

    return {
        "acc1": acc,
        "label_mapping": mapping,
        "predicted_labels": [int(v.item()) for v in pred_labels],
        "target_labels": [int(v.item()) for v in target_labels],
    }


def run_linear_finetune(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    args,
) -> Dict[str, float]:
    num_labels = int(torch.unique(train_labels).numel())
    classifier = LinearClassifier(train_feats.shape[1], num_labels).to(train_feats.device)

    optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_ds = torch.utils.data.TensorDataset(train_feats, train_labels)
    train_loader = DataLoader(train_ds, batch_size=args.linear_batch_size, shuffle=True, num_workers=0)

    # The test set is only evaluated once, after the full training run: peeking at
    # test accuracy every epoch and reporting the max is a biased (inflated) metric.
    for epoch in range(args.linear_epochs):
        classifier.train()
        loss_sum = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            logits = classifier(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1

        if args.print_logs and (epoch % max(1, args.linear_epochs // 10) == 0 or epoch == args.linear_epochs - 1):
            avg_loss = loss_sum / max(1, n_batches)
            _log(True, f"[linear] epoch={epoch:03d} loss={avg_loss:.4f}")

    classifier.eval()
    with torch.no_grad():
        test_logits = classifier(test_feats)
        acc = _accuracy(test_logits, test_labels)

    if args.print_logs:
        _log(True, f"[linear] final test_acc={acc:.2f} (single evaluation after {args.linear_epochs} epochs)")

    return {"acc1": acc}


# Downstream heads from the Mantis / MantisV2 evaluation protocol, so our numbers
# are comparable to the paper's per-dataset tables.
#   rf     -- verbatim from vfeofanov/mantis (single_channel_extract_feats.ipynb
#             and three other notebooks): no scaler, 200 trees.
#   logreg -- MantisV2 sec. 5.3: "we couple the Standard Scaler and Logistic
#             Regression from the scikit-learn package. We set the maximum number
#             of iterations to 500 and leave the other hyperparameters to the
#             default ones, including the solver, which is L-BFGS-B."
# random_state is inert for the lbfgs solver but is kept to mirror the protocol.
def _build_sklearn_head(kind: str):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
    raise ValueError(f"unknown sklearn head: {kind}")


def run_sklearn_head(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    kind: str,
    print_logs: bool = False,
) -> float:
    """Fit `kind` on the frozen features and return test accuracy in percent."""
    x_train = train_feats.detach().float().cpu().numpy()
    x_test = test_feats.detach().float().cpu().numpy()
    y_train = train_labels.detach().cpu().numpy()
    y_test = test_labels.detach().cpu().numpy()

    clf = _build_sklearn_head(kind)
    clf.fit(x_train, y_train)
    acc = float((clf.predict(x_test) == y_test).mean() * 100.0)

    _log(print_logs, f"[{kind}] test_acc={acc:.2f}")
    return acc


def run_zero_shot(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    args,
) -> Dict[str, float]:
    train_feats = nn.functional.normalize(train_feats, dim=1)
    test_feats = nn.functional.normalize(test_feats, dim=1)

    unique = torch.unique(train_labels)
    prototypes = []
    for c in unique:
        mask = train_labels == c
        prototypes.append(train_feats[mask].mean(dim=0, keepdim=True))
    prototypes = torch.cat(prototypes, dim=0)
    prototypes = nn.functional.normalize(prototypes, dim=1)

    logits = test_feats @ prototypes.t()
    pred_idx = logits.argmax(dim=1)

    if args.search_label_permutations:
        return _best_label_permutation_accuracy(pred_idx, test_labels, unique, torch.unique(test_labels))

    pred_labels = unique[pred_idx]
    acc = (pred_labels == test_labels).float().mean().item() * 100.0
    return {"acc1": acc, "label_mapping": {int(u.item()): int(u.item()) for u in unique}}


def maybe_run_tsne(
    feats: torch.Tensor,
    labels: torch.Tensor,
    out_path: str,
    enabled: bool,
    print_logs: bool,
    dataset_name: str,
    mode_tag: str,
    checkpoint_tag: str,
) -> None:
    if not enabled:
        return
    try:
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
    except Exception as e:
        _log(print_logs, f"[tsne] skipped: missing dependency ({e})")
        return

    X = feats.detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    X = StandardScaler().fit_transform(X)
    tsne = TSNE(n_components=2, init="pca", learning_rate="auto", random_state=0)
    Z = tsne.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(Z[:, 0], Z[:, 1], c=y, s=8, cmap="tab20", alpha=0.8)
    plt.title(f"t-SNE of test features - dataset {dataset_name} - mode {mode_tag} - ckpt {checkpoint_tag}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    _log(print_logs, f"[tsne] saved: {out_path}")


# evaluate_one_dataset is called once per dataset, but the backbone only depends
# on the checkpoint -- rebuilding it 130 times per sweep meant re-reading a 1.2 GB
# .pth for every dataset. Cache the last one; a sweep uses one checkpoint per
# process, so this holds a single entry.
_BACKBONE_CACHE: Dict[Tuple[str, str, str], nn.Module] = {}


def _cached_backbone(arch: str, checkpoint_path: str, checkpoint_key: str, print_logs: bool) -> nn.Module:
    key = (arch, checkpoint_path, checkpoint_key)
    if key not in _BACKBONE_CACHE:
        _BACKBONE_CACHE.clear()
        _BACKBONE_CACHE[key] = _build_backbone(arch, checkpoint_path, checkpoint_key, print_logs)
    return _BACKBONE_CACHE[key]


def evaluate_one_dataset(dataset_dir: str, args) -> Dict[str, float]:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    device_ids = []
    if args.device_ids.strip():
        device_ids = [int(x.strip()) for x in args.device_ids.split(",") if x.strip()]

    if args.use_data_parallel and device.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        if not device_ids:
            device_ids = list(range(torch.cuda.device_count()))
        device = torch.device(f"cuda:{device_ids[0]}")

    _log(args.print_logs, f"device={device}")

    backbone = _cached_backbone(args.arch, args.checkpoint_path, args.checkpoint_key, args.print_logs)
    backbone = backbone.to(device)
    model = _FeatureExtractor(backbone).to(device)
    if args.use_data_parallel and device.type == "cuda" and len(device_ids) > 1:
        model = nn.DataParallel(model, device_ids=device_ids, output_device=device_ids[0])
        _log(args.print_logs, f"using DataParallel on cuda devices: {device_ids}")
    model.eval()

    eval_transform = pth_transforms.Compose(
        [
            pth_transforms.Resize((224, 224), interpolation=3),
            pth_transforms.ToTensor(),
            pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    train_pt = os.path.join(dataset_dir, "train.pt")
    test_pt = os.path.join(dataset_dir, "test.pt")

    tmp_train = torch.load(train_pt, map_location="cpu")
    mins, maxs = _nan_safe_channel_range(tmp_train["samples"])

    train_ds = UCRCLSAImageDataset(
        train_pt, transform=eval_transform, channel_mins=mins, channel_maxs=maxs, image_mode=args.image_mode
    )
    test_ds = UCRCLSAImageDataset(
        test_pt, transform=eval_transform, channel_mins=mins, channel_maxs=maxs, image_mode=args.image_mode
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
    )

    with torch.no_grad():
        train_feats, train_labels = extract_features(model, train_loader, args, device)
        test_feats, test_labels = extract_features(model, test_loader, args, device)

    mode_tag = "linearfinetune" if args.linear_finetune else "zeroshot"
    ds_name = os.path.basename(dataset_dir)
    checkpoint_tag = _sanitize_tag(args.checkpoint_tag) if args.checkpoint_tag else "checkpoint"

    tsne_out_dir = os.path.join(args.output_dir, "tsne")
    maybe_run_tsne(
        test_feats,
        test_labels,
        os.path.join(tsne_out_dir, f"tsne_{ds_name}_{mode_tag}_{checkpoint_tag}.png"),
        args.compute_tsne,
        args.print_logs,
        ds_name,
        mode_tag,
        checkpoint_tag,
    )

    # All requested heads are fit on the SAME frozen features, so the comparison
    # isolates the head and the extra two cost almost nothing next to the forwards.
    requested = [c.strip() for c in args.classifiers.split(",") if c.strip()]
    unknown = set(requested) - {"ours", "logreg", "rf"}
    if unknown:
        raise ValueError(f"unknown --classifiers entries: {sorted(unknown)}")

    results: Dict[str, object] = {}
    if "ours" in requested:
        if args.linear_finetune:
            results = run_linear_finetune(train_feats, train_labels, test_feats, test_labels, args)
            results["mode"] = "linear_finetune"
        else:
            results = run_zero_shot(train_feats, train_labels, test_feats, test_labels, args)
            results["mode"] = "zero_shot_bestperm" if args.search_label_permutations else "zero_shot"
        results["acc1_ours"] = results.get("acc1")

    for kind in requested:
        if kind == "ours":
            continue
        # One head failing (LR non-convergence, RF memory) must not cost us the others.
        try:
            results[f"acc1_{kind}"] = run_sklearn_head(
                train_feats, train_labels, test_feats, test_labels, kind, args.print_logs
            )
        except Exception as e:
            results[f"error_{kind}"] = str(e)
            _log(args.print_logs, f"[{kind}] FAILED: {e}")

    # `acc1` is what train.py's per-epoch W&B logging reads. Keep it pointing at
    # our head when it ran, else at the first head that produced a number.
    if "acc1" not in results:
        for kind in requested:
            if f"acc1_{kind}" in results:
                results["acc1"] = results[f"acc1_{kind}"]
                results["mode"] = kind
                break

    results["num_classes"] = int(torch.unique(train_labels).numel())
    results["train_size"] = int(train_labels.numel())
    results["test_size"] = int(test_labels.numel())
    return results


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "json"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "tsne"), exist_ok=True)

    if args.dataset.lower() == "all":
        dataset_names = sorted(
            [
                d
                for d in os.listdir(args.data_root)
                if os.path.isdir(os.path.join(args.data_root, d))
                and os.path.isfile(os.path.join(args.data_root, d, "train.pt"))
                and os.path.isfile(os.path.join(args.data_root, d, "test.pt"))
            ]
        )
    else:
        dataset_names = [args.dataset]

    skipped = []

    if args.only_single_channel:
        kept = []
        for d in dataset_names:
            ds_dir = os.path.join(args.data_root, d)
            train_pt = os.path.join(ds_dir, "train.pt")
            test_pt = os.path.join(ds_dir, "test.pt")
            try:
                train_c = _dataset_num_channels(train_pt)
                test_c = _dataset_num_channels(test_pt)
            except Exception as e:
                skipped.append({"dataset": d, "reason": f"channel_check_failed: {e}"})
                continue

            if train_c == 1 and test_c == 1:
                kept.append(d)
            else:
                skipped.append(
                    {
                        "dataset": d,
                        "reason": f"not_single_channel(train_C={train_c}, test_C={test_c})",
                    }
                )

        dataset_names = kept

    if not args.include_excluded_datasets:
        kept = []
        for d in dataset_names:
            ds_dir = os.path.join(args.data_root, d)
            train_pt = os.path.join(ds_dir, "train.pt")
            test_pt = os.path.join(ds_dir, "test.pt")
            try:
                train_n, train_l = _dataset_split_meta(train_pt)
                test_n, test_l = _dataset_split_meta(test_pt)
                train_has_nan, train_has_inf = _dataset_has_nan_or_inf(train_pt)
                test_has_nan, test_has_inf = _dataset_has_nan_or_inf(test_pt)
            except Exception as e:
                skipped.append({"dataset": d, "reason": f"meta_check_failed: {e}"})
                continue

            too_small = train_n < args.min_train_samples_for_eval or test_n < args.min_test_samples_for_eval
            too_short = train_l < args.min_sequence_length_for_eval or test_l < args.min_sequence_length_for_eval
            has_bad_values = train_has_nan or train_has_inf or test_has_nan or test_has_inf

            if (args.skip_nan_inf_datasets and has_bad_values) or too_small or too_short:
                reasons = []
                if args.skip_nan_inf_datasets and has_bad_values:
                    reasons.append(
                        "nan_or_inf("
                        f"train_nan={train_has_nan}, train_inf={train_has_inf}, "
                        f"test_nan={test_has_nan}, test_inf={test_has_inf})"
                    )
                if too_small:
                    reasons.append(
                        f"too_small(train={train_n}, test={test_n}, "
                        f"thresholds=train>={args.min_train_samples_for_eval}, test>={args.min_test_samples_for_eval})"
                    )
                if too_short:
                    reasons.append(
                        f"too_short(train_L={train_l}, test_L={test_l}, "
                        f"threshold=L>={args.min_sequence_length_for_eval})"
                    )
                skipped.append({"dataset": d, "reason": " | ".join(reasons)})
                continue

            kept.append(d)

        dataset_names = kept

    out_json = os.path.join(args.output_dir, "json", _result_filename(args))

    def _write_snapshot() -> Dict[str, object]:
        ok_acc = [v["acc1"] for v in all_results.values() if "acc1" in v]
        summary = {
            "num_datasets": len(dataset_names),
            "num_skipped": len(skipped),
            "num_success": len(ok_acc),
            "mean_acc1": float(np.mean(ok_acc)) if ok_acc else None,
        }

        payload = {
            "config": vars(args),
            "summary": summary,
            "skipped_datasets": skipped,
            "results": all_results,
        }

        with open(out_json, "w") as f:
            json.dump(payload, f, indent=2)

        return payload

    all_results = {}
    for name in dataset_names:
        ds_dir = os.path.join(args.data_root, name)
        if not os.path.isdir(ds_dir):
            all_results[name] = {"error": f"missing dataset dir: {ds_dir}"}
            _write_snapshot()
            continue

        try:
            _log(args.print_logs, f"\n=== Evaluating {name} ===")
            all_results[name] = evaluate_one_dataset(ds_dir, args)
            # Summarise every head that ran. Indexing 'acc1' directly would raise
            # inside the try when all heads failed, and the except below would then
            # discard the per-head error detail we just collected.
            accs = {k[len("acc1_") :]: v for k, v in all_results[name].items() if k.startswith("acc1_")}
            _log(args.print_logs, " ".join(f"{k}={v:.2f}" for k, v in accs.items()) or "no head produced a result")
        except Exception as e:
            all_results[name] = {"error": str(e)}

        _write_snapshot()

    payload = _write_snapshot()
    summary = payload["summary"]

    if args.print_logs:
        print(json.dumps(summary, indent=2), flush=True)
        print(f"saved results: {out_json}", flush=True)
    else:
        print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("DINOv3 UCR_CLSA evaluation")

    parser.add_argument("--checkpoint_path", default="", type=str, help="Path to DINOv3 checkpoint (.pth).")
    parser.add_argument(
        "--checkpoint_key", default="model", type=str, help="Checkpoint key to load (model by default)."
    )
    parser.add_argument("--checkpoint_tag", default="", type=str, help="Tag used in output filenames.")

    parser.add_argument(
        "--linear_finetune",
        default=True,
        type=bool_flag,
        help="True: train linear head. False: zero-shot prototype eval.",
    )
    parser.add_argument(
        "--search_label_permutations",
        default=True,
        type=bool_flag,
        help="If true and zero-shot is enabled, search best label remapping.",
    )
    parser.add_argument(
        "--classifiers",
        default="ours",
        type=str,
        help=(
            "Comma-separated downstream heads fit on the frozen features: "
            "'ours' (linear head, --linear_finetune / zero-shot path), "
            "'logreg' (StandardScaler + LogisticRegression, MantisV2 protocol), "
            "'rf' (RandomForestClassifier, Mantis repo protocol). "
            "Default 'ours' keeps the training-time eval unchanged."
        ),
    )
    parser.add_argument("--print_logs", default=True, type=bool_flag)
    parser.add_argument("--compute_tsne", default=False, type=bool_flag)

    parser.add_argument(
        "--data_root", default="/home/yanivgra/Frequency-masked-Embedding-Inference/datasets_clsa/UCR_CLSA", type=str
    )
    parser.add_argument("--dataset", default="all", type=str, help='Dataset name or "all".')
    parser.add_argument("--output_dir", default="./eval_ucr_clsa_dinov3", type=str)
    parser.add_argument("--result_filename", default="", type=str)

    parser.add_argument("--include_excluded_datasets", default=False, type=bool_flag)
    parser.add_argument("--only_single_channel", default=False, type=bool_flag)
    parser.add_argument(
        "--image_mode",
        default="delay",
        type=str,
        choices=["delay", "morlet"],
        help="Image representation; MUST match how the checkpoint was trained (delay embedding vs Morlet wavelet).",
    )
    parser.add_argument("--skip_nan_inf_datasets", default=True, type=bool_flag)
    parser.add_argument("--min_train_samples_for_eval", default=30, type=int)
    parser.add_argument("--min_test_samples_for_eval", default=30, type=int)
    parser.add_argument("--min_sequence_length_for_eval", default=30, type=int)

    parser.add_argument(
        "--arch", default="dinov3_vitb16", type=str, choices=["dinov3_vits16", "dinov3_vitb16", "dinov3_vitl16"]
    )
    parser.add_argument("--avgpool_patchtokens", default=True, type=bool_flag)

    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--linear_batch_size", default=256, type=int)
    parser.add_argument("--linear_epochs", default=300, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--device", default="", type=str, help="Optional override, e.g. cuda:0 or cpu.")
    parser.add_argument(
        "--use_data_parallel",
        default=False,
        type=bool_flag,
        help="Enable nn.DataParallel when multiple CUDA devices are available.",
    )
    parser.add_argument(
        "--device_ids",
        default="",
        type=str,
        help="Comma-separated CUDA ids for DataParallel, e.g. '0,1'. Empty uses all visible GPUs.",
    )

    main(parser.parse_args())
