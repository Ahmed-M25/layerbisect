"""Loading models, making inputs, and recording each layer's output."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedModel

PROMPT = "The capital of France is Paris. The capital of Japan is"


def load(model_id: str, attn: str, dtype: torch.dtype) -> PreTrainedModel:
    """Load a model in eval mode. model_id is a HF name, or "tiny" for a small random llama."""
    if model_id == "tiny":
        torch.manual_seed(0)  # same weights every time
        cfg = LlamaConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=1000,
        )
        cfg._attn_implementation = attn
        return LlamaForCausalLM(cfg).to(dtype).eval()
    return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, attn_implementation=attn).eval()


def get_input_ids(model_id: str) -> torch.Tensor:
    """Token ids, shape (1, seq_len). Made once and given to every run."""
    if model_id == "tiny":
        torch.manual_seed(1)  # tiny model has no real vocab, so random tokens
        return torch.randint(0, 1000, (1, 32))
    tok = AutoTokenizer.from_pretrained(model_id)
    return tok(PROMPT, return_tensors="pt").input_ids


@torch.no_grad()
def hidden_states(model: PreTrainedModel, input_ids: torch.Tensor) -> list[torch.Tensor]:
    """Output of every layer as fp32. Entry i is layer i."""
    out = model(input_ids, output_hidden_states=True)
    return [h.float() for h in out.hidden_states[1:]]  # skip [0], that's the embeddings
