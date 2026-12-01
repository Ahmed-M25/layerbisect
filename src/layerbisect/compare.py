"""The core idea: compare a suspect to the truth, using a noise floor to ignore rounding.

For each layer:
  ratio = (suspect's error vs truth) / (noise's error vs truth)
Around 1 means it's just rounding. The first layer that goes over THRESHOLD and
stays over it is the one that broke.
"""

from dataclasses import dataclass

import torch
from transformers import PreTrainedModel

from layerbisect.models import hidden_states

THRESHOLD = 5.0  # ratio where a layer counts as broken
PERSIST = 2  # how many layers after it also have to be over


@dataclass
class Result:
    """What a comparison found. Each list has one entry per layer."""

    errors: list[float]  # suspect vs truth
    floors: list[float]  # noise vs truth, how much error is normal
    ratios: list[float]  # errors / floors
    culprit: int | None  # first broken layer, or None if everything matches


def rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    """||x - ref|| / ||ref||, so 0.01 means off by about 1%."""
    return ((x - ref).norm() / ref.norm()).item()


def find_culprit(ratios: list[float]) -> int | None:
    """First layer over THRESHOLD that stays over it for the next PERSIST layers, or None.

    Has to stay high because a real bug messes up its own layer and everything
    after it, one random spike doesn't count.
    """
    for i in range(len(ratios)):
        if all(r > THRESHOLD for r in ratios[i : i + PERSIST + 1]):
            return i
    return None


def compare(
    truth: PreTrainedModel, noise: PreTrainedModel, suspect: PreTrainedModel, input_ids: torch.Tensor
) -> Result:
    """Run all three models on the same input and find where the suspect breaks.

    truth should be in fp64. noise has to be the truth converted to the SAME precision
    as the suspect. a bf16 floor for an fp32 suspect is way too loose and hides real
    bugs (found this in testing).
    """
    h_truth = hidden_states(truth, input_ids)
    h_noise = hidden_states(noise, input_ids)
    h_sus = hidden_states(suspect, input_ids)

    errors = [rel_err(s, t) for s, t in zip(h_sus, h_truth)]
    floors = [rel_err(n, t) for n, t in zip(h_noise, h_truth)]
    ratios = [e / max(f, 1e-12) for e, f in zip(errors, floors)]  # max so we never divide by 0
    return Result(errors, floors, ratios, find_culprit(ratios))
