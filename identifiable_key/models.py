"""Loading language models, and reading and writing their hidden states.

"The hidden state after block l" is the output of the l-th transformer block, counting from 1.
"""
from contextlib import contextmanager
from typing import NamedTuple, Optional

import torch

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


class Spec(NamedTuple):
    repo: str
    blocks: int
    revision: Optional[str] = None

    @property
    def layer(self):
        """The one layer used for this model throughout: a third of the way up. Chosen by rule, not by results."""
        return round(self.blocks / 3)


MODELS = {
    "qwen15": Spec("Qwen/Qwen2.5-1.5B", 28),
    "qwen7": Spec("Qwen/Qwen2.5-7B", 28),
    "qwen14": Spec("Qwen/Qwen2.5-14B", 48),
    "mistral7": Spec("mistralai/Mistral-7B-v0.1", 32),
    "deepseek7": Spec("deepseek-ai/deepseek-llm-7b-base", 30, "refs/pr/3"),   # this revision has safetensors
    "falcon7": Spec("tiiuae/Falcon3-7B-Base", 28),
    "granite8": Spec("ibm-granite/granite-3.1-8b-base", 40),
    "olmo7": Spec("allenai/OLMo-2-1124-7B", 32),
    "olmo13": Spec("allenai/OLMo-2-1124-13B", 40),
    "yi9": Spec("01-ai/Yi-1.5-9B", 48),
}


def load(name, dtype=torch.float32, device=DEVICE):
    """(tokenizer, model) for a name in MODELS or any Hugging Face id with a Llama-style `model.model.layers`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = MODELS.get(name)
    repo, revision = (spec.repo, spec.revision) if spec else (name, None)
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=dtype).eval().to(device).requires_grad_(False)
    return tok, model


def start_token(tok):
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def capture(model, layer):
    """with capture(model, 9) as box: model(ids); box["h"] is the hidden state after block 9."""
    box = {}
    hook = model.model.layers[layer - 1].register_forward_hook(lambda m, i, o: box.__setitem__("h", _hidden(o).detach().float()))
    try:
        yield box
    finally:
        hook.remove()


@contextmanager
def edit(model, layer, fn):
    """Run the model with fn applied, in place, to the hidden state after a block."""
    def hook(m, i, o):
        fn(_hidden(o))
        return o
    handle = model.model.layers[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def left_pad(tok, sequences, device):
    """(ids, attention mask, offset of each sequence) for sequences of different lengths."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    n = max(map(len, sequences))
    ids = torch.tensor([[pad] * (n - len(s)) + list(s) for s in sequences], device=device)
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in sequences], device=device)
    return ids, mask, [n - len(s) for s in sequences]


def encode_name(tok, text, end):
    """Token ids of `text` with a start token, and the position of the last token that begins before character `end`."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    pos = max((i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < end), default=-1)
    return [start_token(tok)] + enc["input_ids"], pos + 1
