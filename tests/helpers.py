"""Test-only helpers: building tiny model setups and injecting fake bugs."""

import copy

import torch
from transformers import PreTrainedModel

from layerbisect.models import load


def tiny_setup(suspect_attn: str = "eager", dtype: torch.dtype = torch.float32):
    """Truth (fp64), noise (truth at the suspect's precision) and suspect, all with the same weights."""
    truth = load("tiny", "eager", torch.float64)
    noise = copy.deepcopy(truth).to(dtype)
    suspect = load("tiny", suspect_attn, dtype)
    suspect.load_state_dict(truth.state_dict())
    return truth, noise, suspect


def inject_bug(model: PreTrainedModel, layer: int, scale: float = 1.05) -> None:
    """Fake bug: make one layer's MLP output weights `scale` times bigger (default 5%)."""
    with torch.no_grad():
        model.model.layers[layer].mlp.down_proj.weight.mul_(scale)
