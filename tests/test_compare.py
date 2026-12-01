"""Checks that layerbisect finds bugs where they are, and stays quiet when there are none."""

import pytest
import torch
from helpers import inject_bug, tiny_setup

from layerbisect import compare
from layerbisect.compare import find_culprit
from layerbisect.models import get_input_ids

INPUT = get_input_ids("tiny")


@pytest.mark.parametrize("layer", [0, 3, 5, 7])  # first, middle and last layers
def test_finds_injected_bug(layer):
    truth, noise, suspect = tiny_setup()
    inject_bug(suspect, layer)
    assert compare(truth, noise, suspect, INPUT).culprit == layer


def test_clean_pair_no_alarm():
    # sdpa and eager are the same maths, so nothing should be flagged
    truth, noise, suspect = tiny_setup(suspect_attn="sdpa")
    assert compare(truth, noise, suspect, INPUT).culprit is None


def test_clean_bf16_no_alarm():
    truth, noise, suspect = tiny_setup(dtype=torch.bfloat16)
    assert compare(truth, noise, suspect, INPUT).culprit is None


def test_finds_big_bug_in_bf16():
    truth, noise, suspect = tiny_setup(dtype=torch.bfloat16)
    inject_bug(suspect, 5, scale=2.0)
    assert compare(truth, noise, suspect, INPUT).culprit == 5


@pytest.mark.xfail(strict=True, reason="open problem: a 5% bug hides inside bf16 rounding noise")
def test_finds_small_bug_in_bf16():
    truth, noise, suspect = tiny_setup(dtype=torch.bfloat16)
    inject_bug(suspect, 5)
    assert compare(truth, noise, suspect, INPUT).culprit == 5


def test_single_spike_is_ignored():
    # layer 2 jumps but drops straight back, so it's noise, not a bug
    assert find_culprit([1.0, 1.0, 50.0, 1.0, 1.0]) is None


def test_bug_that_stays_high_is_found():
    assert find_culprit([1.0, 1.0, 50.0, 40.0, 45.0]) == 2
