import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """LoRA (Low-Rank Adaptation) wrapper for nn.Linear.

    Freezes the original weight/bias and adds two low-rank trainable matrices
    A and B such that the effective forward pass becomes:
        y = Wx + b + (alpha / rank) * B @ A @ x
    """

    def __init__(self, linear: nn.Linear, rank: int = 4, alpha: float = 1.0, dropout: float = 0.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Wrap the original linear layer — freeze its parameters
        self.linear = linear
        for param in self.linear.parameters():
            param.requires_grad = False

        out_features, in_features = linear.weight.shape

        # LoRA low-rank matrices
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.linear(x)
        if not self.merged:
            lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
            result = result + lora_out * self.scaling
        return result

    def merge(self) -> None:
        """Merge LoRA weights into the original weight matrix (for inference)."""
        if not self.merged:
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.linear.weight.data += delta
            self.merged = True

    def unmerge(self) -> None:
        """Unmerge LoRA weights to resume training."""
        if self.merged:
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.linear.weight.data -= delta
            self.merged = False

    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias


def apply_lora_to_clip(
    model: nn.Module,
    rank: int = 4,
    alpha: float = 1.0,
    dropout: float = 0.0,
    target_module_names: tuple = ("out_proj", "c_fc", "c_proj"),
) -> list:
    """Recursively apply LoRA to target Linear layers inside a CLIP model.

    Args:
        model:  The CLIP model (or any nn.Module).
        rank:   LoRA low-rank dimension.
        alpha:  LoRA scaling factor.
        dropout:Dropout rate for the LoRA path.
        target_module_names: Names of nn.Linear sub-modules to inject LoRA into
                             (checked against the *last segment* of the path).

    Returns:
        List of full dotted paths that were replaced.
    """
    replaced_paths = []

    def _walk(module: nn.Module, parent: nn.Module, attr_name: str, prefix: str = ""):
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if name in target_module_names:
                    lora_layer = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
                    setattr(module, name, lora_layer)
                    replaced_paths.append(full)
            else:
                _walk(child, module, name, full)

    _walk(model, model, "")
    print(f"[LoRA] 已注入 {len(replaced_paths)} 个模块 → "
          f"rank={rank}, alpha={alpha}, dropout={dropout}")
    return replaced_paths


def merge_lora(model: nn.Module) -> int:
    """Merge all LoRA weights in the model. Returns count of merged layers."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear) and not module.merged:
            module.merge()
            count += 1
    return count


def unmerge_lora(model: nn.Module) -> int:
    """Unmerge all LoRA weights in the model. Returns count of unmerged layers."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear) and module.merged:
            module.unmerge()
            count += 1
    return count


def get_lora_stats(model: nn.Module) -> dict:
    """Return parameter counts related to LoRA."""
    lora_a_b = 0
    fusion_params = 0
    frozen_params = 0

    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_a_b += p.numel()
        elif p.requires_grad:
            fusion_params += p.numel()
        else:
            frozen_params += p.numel()

    return {
        "lora_params": lora_a_b,
        "fusion_params": fusion_params,
        "frozen_params": frozen_params,
        "total_trainable": lora_a_b + fusion_params,
    }


def _collect_lora_param_prefixes(model: nn.Module) -> list:
    """Internal helper — not used externally but kept for debugging."""
    prefixes = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            prefixes.append(name)
    return prefixes
