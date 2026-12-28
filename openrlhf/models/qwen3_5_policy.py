from functools import partial, wraps

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5CausalLMOutputWithPast
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration as HFQwen3_5

from .utils import compute_entropy, log_probs_from_logits


class PolicyHead(torch.nn.Linear):
    """Project and score chunks within one ZeRO-managed call to the LM head."""

    def __init__(self, head):
        if type(head) is not torch.nn.Linear or head.bias is not None or hasattr(head, "_hf_hook"):
            raise ValueError("Chunked Qwen3.5 scoring requires a plain bias-free lm_head without dispatch hooks.")
        super().__init__(head.in_features, head.out_features, bias=False, device="meta")
        self.weight = head.weight  # Preserve tied or already-partitioned pretrained weights.

    def forward(self, hidden, *, targets=None, chunk_size=0, temperature=1.0, return_entropy=False):
        project = super().forward
        if targets is None:
            return project(hidden)

        def score_chunk(h, labels):
            logits = project(h).float()
            if temperature != 1.0:
                logits.div_(temperature)
            selected = log_probs_from_logits(logits, labels)
            if return_entropy:
                return torch.stack((selected, compute_entropy(logits)), dim=1)
            return selected[:, None]

        score = score_chunk
        if torch.is_grad_enabled():
            score = partial(checkpoint, score_chunk, use_reentrant=False, preserve_rng_state=False)
        rows = hidden.flatten(0, -2).split(chunk_size)
        labels = targets.flatten().split(chunk_size)
        return torch.cat([score(h, y) for h, y in zip(rows, labels)]).reshape(*targets.shape, -1)


class Qwen3_5ForConditionalGeneration(HFQwen3_5):
    """Keep the HF checkpoint architecture and run the dense policy head inside the DeepSpeed forward."""

    @wraps(HFQwen3_5.forward)
    def forward(self, *args, policy_scoring=None, **kwargs):
        if policy_scoring is None:
            return super().forward(*args, **kwargs)
        if type(self.lm_head) is not PolicyHead:
            raise ValueError("Chunked Qwen3.5 scoring requires an unmodified policy head.")
        backbone = self.model(*args, **kwargs)
        scores = self.lm_head(backbone.last_hidden_state, **policy_scoring)
        output = Qwen3_5CausalLMOutputWithPast(
            past_key_values=backbone.past_key_values,
            hidden_states=backbone.hidden_states,
            attentions=backbone.attentions,
            rope_deltas=backbone.rope_deltas,
        )
        output["log_probs"] = scores[..., 0]
        if policy_scoring["return_entropy"]:
            output["entropy"] = scores[..., 1]
        return output
