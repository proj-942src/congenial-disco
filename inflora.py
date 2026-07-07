"""
inflora.py — InfLoRA baseline (E1).

InfLoRA's null-space is built from the INPUT ACTIVATION covariance of the
LoRA layer (not from the loss gradient / output Jacobian). This is worth
being precise about in the paper: InfLoRA's notion of "importance" doesn't
come from a classification-specific object either — it's a third geometry
(input-statistics-based), distinct from both the classification-Fisher story
and our localization-Jacobian story. Report whatever you observe honestly;
don't force it into the "classification vs regression" narrative if the
data doesn't support it (see proposal risk-mitigation notes).

Mechanism: hook the input to the LoRA-adapted linear layer(s), collect
activations over a small anchor set, take the top-`rank` right singular
vectors of the activation matrix as the protected subspace, and project new
gradients (of the LoRA A/B matrices feeding from that input) onto the
orthogonal complement.
"""

from typing import Dict, List

import torch
import torch.nn as nn

from model_interface import LGAModelWrapper, regression_loss


class ActivationRecorder:
    """Registers forward hooks on named LoRA linear layers and records their inputs."""

    def __init__(self, model: nn.Module, layer_names: List[str]):
        self.activations: Dict[str, List[torch.Tensor]] = {n: [] for n in layer_names}
        self.handles = []
        name_to_module = dict(model.named_modules())
        for name in layer_names:
            module = name_to_module[name]
            handle = module.register_forward_hook(self._make_hook(name))
            self.handles.append(handle)

    def _make_hook(self, name):
        def hook(module, inputs, output):
            # inputs[0]: (B, ..., in_features) — flatten all but last dim
            x = inputs[0].detach()
            self.activations[name].append(x.reshape(-1, x.shape[-1]).cpu())

        return hook

    def clear(self):
        for k in self.activations:
            self.activations[k] = []

    def remove(self):
        for h in self.handles:
            h.remove()


def compute_input_subspaces(
    wrapper: LGAModelWrapper, layer_names: List[str], anchor_loader, rank: int = 8
) -> Dict[str, torch.Tensor]:
    """Returns {layer_name: (rank, in_features) orthonormal basis of its input activation subspace}."""
    recorder = ActivationRecorder(wrapper.model, layer_names)
    wrapper.model.eval()
    with torch.no_grad():
        for batch in anchor_loader:
            wrapper.predict(batch)

    subspaces = {}
    for name, acts in recorder.activations.items():
        # CPU torch.linalg.svd does not support bf16 (the activations were
        # recorded in the model's runtime dtype); upcast to fp32 for the SVD.
        X = torch.cat(acts, dim=0).float()  # (N, in_features)
        U, S, Vt = torch.linalg.svd(X, full_matrices=False)
        subspaces[name] = Vt[:rank]  # (rank, in_features)

    recorder.remove()
    return subspaces


def project_lora_grad_inflora(
    wrapper: LGAModelWrapper, subspaces: Dict[str, torch.Tensor], layer_names: List[str]
) -> None:
    """
    Projects the .grad of each named LoRA layer's A-matrix (the one that
    reads from the recorded input) onto the orthogonal complement of the
    stored input-activation subspace, in place. Call this after loss.backward()
    and before optimizer.step().

    NOTE: exact parameter naming depends on how peft names LoRA A/B matrices
    for your target modules (typically `...lora_A.default.weight`). Adjust
    `_lora_A_param_name` below to match what `wrapper.lora_named_parameters()`
    actually prints for your model — run
        for n in wrapper.lora_named_parameters(): print(n)
    once to check.
    """
    named_params = wrapper.lora_named_parameters()
    for layer in layer_names:
        pname = _lora_A_param_name(layer)
        if pname not in named_params:
            continue
        p = named_params[pname]
        if p.grad is None:
            continue
        basis = subspaces[layer].to(p.grad.device)  # (rank, in_features)
        # p.grad shape: (r, in_features) for a standard LoRA A matrix
        coeff = p.grad @ basis.T  # (r, rank)
        proj = coeff @ basis  # (r, in_features)
        p.grad -= proj


def _lora_A_param_name(layer_name: str) -> str:
    return f"{layer_name}.lora_A.default.weight"
