"""LoRA linear wrapper module.

Provides `LoRALinear` and `apply_manual_lora` for wrapping `nn.Linear` modules
with low-rank adapters.
"""

import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dinov3.utils import named_replace


class LoRALinear(nn.Linear):
    """LoRA wrapper for a Linear layer.

    This class keeps the original linear weights frozen and adds two low-rank
    trainable matrices (`lora_A`, `lora_B`) together with dropout and scaling.
    The forward pass computes base linear output plus the scaled low-rank update.
    """

    def __init__(self, base_layer: nn.Linear, *, rank: int, alpha: float, dropout: float) -> None:
        super().__init__(
            in_features=base_layer.in_features,
            out_features=base_layer.out_features,
            bias=base_layer.bias is not None,
            device=base_layer.weight.device,
            dtype=base_layer.weight.dtype,
        )

        self.weight = base_layer.weight
        self.weight.requires_grad_(False)
        if base_layer.bias is not None:
            self.bias = base_layer.bias
            self.bias.requires_grad_(False)
        else:
            self.bias = None

        if hasattr(base_layer, "bias_mask") and base_layer.bias_mask is not None:
            self.register_buffer("bias_mask", base_layer.bias_mask)

        self.rank = rank
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(
            torch.empty(rank, self.in_features, device=self.weight.device, dtype=self.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.empty(self.out_features, rank, device=self.weight.device, dtype=self.weight.dtype)
        )
        self.merged = False

    def reset_lora_parameters(self, adapter_name: str | None = None, init_lora_weights: bool = True) -> None:
        """(Re)initialize the LoRA adapter parameters.

        Args:
            adapter_name: kept for API compatibility with PEFT-style callers (ignored).
            init_lora_weights: if False, zero the adapters; if True, initialize A/B.
        """
        del adapter_name
        if not init_lora_weights:
            nn.init.zeros_(self.lora_A)
            nn.init.zeros_(self.lora_B)
            return

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, input: Tensor) -> Tensor:
        """Compute the forward pass.

        Returns base_layer(input) + scaled * (input -> A -> B) with dropout applied.
        """
        if self.bias is None:
            base_bias = None
        elif hasattr(self, "bias_mask") and self.bias_mask is not None:
            base_bias = self.bias * self.bias_mask.to(dtype=self.bias.dtype)
        else:
            base_bias = self.bias

        if self.merged:
            return F.linear(input, self.weight, base_bias)

        output = F.linear(input, self.weight, base_bias)
        lora_update = F.linear(self.lora_dropout(input), self.lora_A)
        lora_update = F.linear(lora_update, self.lora_B)
        return output + lora_update * self.scaling

    def merge(self) -> nn.Linear:
        """Fold the LoRA update into the frozen base weight and disable adapters.

        Returns:
            The same layer, now serving the merged base weights only.
        """
        if self.merged:
            return self

        merged_weight = self.weight + self.scaling * (self.lora_B @ self.lora_A)
        self.weight = nn.Parameter(merged_weight.detach())
        self.weight.requires_grad_(False)
        self._parameters.pop("lora_A", None)
        self._parameters.pop("lora_B", None)
        if hasattr(self, "lora_A"):
            delattr(self, "lora_A")
        if hasattr(self, "lora_B"):
            delattr(self, "lora_B")
        if hasattr(self, "lora_dropout"):
            delattr(self, "lora_dropout")
        self.merged = True
        return self


def _should_wrap_lora_module(module: nn.Module, name: str, target_modules: Sequence[str]) -> bool:
    """Decide whether a module should be replaced by a `LoRALinear`.

    Criteria:
    - Must be an `nn.Linear` (or subclass)
    - Must not already be a `LoRALinear`
    - The final name component must be listed in `target_modules`.
    """
    if not isinstance(module, nn.Linear):
        return False
    if isinstance(module, LoRALinear):
        return False
    if name.split(".")[-1] not in target_modules:
        return False
    return True


def apply_manual_lora(
    model: nn.Module,
    *,
    target_modules: Sequence[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> nn.Module:
    """Walk `model` and replace matching linear modules with `LoRALinear`.

    Args:
        model: the root module to modify in-place (returns the modified model).
        target_modules: sequence of final attribute names to wrap (e.g., ["qkv", "proj"]).
        rank, alpha, dropout: LoRA hyperparameters used to construct adapters.

    Raises:
        RuntimeError: if no modules were matched and wrapped.
    """
    wrapped_count = 0

    def replace(module: nn.Module, name: str) -> nn.Module:
        nonlocal wrapped_count
        if _should_wrap_lora_module(module, name, target_modules):
            wrapped_count += 1
            return LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        return module

    model = named_replace(replace, model)
    if wrapped_count == 0:
        raise RuntimeError(f"Manual LoRA requested, but no modules matched targets: {list(target_modules)}")
    return model


def merge_all_lora_layers(model: nn.Module) -> nn.Module:
    """Merge every `LoRALinear` module found under `model` in-place."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
    return model
