"""Command line entry point: `layerbisect --model tiny --suspect sdpa`."""

import argparse
import copy

import torch

from layerbisect.compare import compare
from layerbisect.models import get_input_ids, load
from layerbisect.report import print_result


def main() -> None:
    p = argparse.ArgumentParser(description="Find the first layer where two model runs stop matching.")
    p.add_argument("--model", default="tiny", help='HF model name, or "tiny" for a random test model')
    p.add_argument("--suspect", default="sdpa", choices=["eager", "sdpa"], help="attention code for the suspect")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"], help="suspect's precision")
    args = p.parse_args()

    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    input_ids = get_input_ids(args.model)

    truth = load(args.model, "eager", torch.float64)
    noise = copy.deepcopy(truth).to(dtype)
    suspect = load(args.model, args.suspect, dtype)
    if args.model == "tiny":
        suspect.load_state_dict(truth.state_dict())  # built separately, so copy the weights over

    result = compare(truth, noise, suspect, input_ids)
    print_result(result, title=f"{args.model}: {args.suspect} {args.dtype} vs fp64 truth")


if __name__ == "__main__":
    main()
