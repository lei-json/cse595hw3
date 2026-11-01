"""Part 1: shared utilities used by SFT, DPO and GRPO.

Implement every function marked TODO.  Tests: tests/test_common.py
"""

from __future__ import annotations

from typing import Optional

import torch


def tokenize_prompt_and_output(prompt_strs: list[str], output_strs: list[str], tokenizer) -> dict[str, torch.Tensor]:
    """Tokenize prompt/output pairs into a right-padded batch for teacher forcing.

    Tokenize each prompt and each output SEPARATELY with
    ``tokenizer.encode(text, add_special_tokens=False)`` and concatenate them.
    Let L be the length of the longest concatenated sequence.  Right-pad every
    sequence to length L with ``tokenizer.pad_token_id``, giving a (B, L) tensor
    ``full``.  Return

        input_ids      = full[:, :-1]                       LongTensor (B, L-1)
        labels         = full[:, 1:]                        LongTensor (B, L-1)
        response_mask  = mask over ``labels`` that is True where the label token
                         belongs to the OUTPUT (not the prompt, not padding).
                         BoolTensor (B, L-1)
    """
    # TODO: your code here
    full = []
    mask = []

    L  = 0
    for i in range(len(prompt_strs)):
        tokenized_prompt = tokenizer.encode(prompt_strs[i], add_special_tokens = False)
        tokenized_output = tokenizer.encode(output_strs[i], add_special_tokens = False)
        full.append(tokenized_prompt + tokenized_output)
        mask.append(len(tokenized_prompt) * [False] + len(tokenized_output) * [True])
        L = max(L, len(full[-1]))
    for entry, masked_entry in zip(full, mask):
        if (len(entry) < L):
            entry.extend([tokenizer.pad_token_id] * (L-len(entry)))
            masked_entry.extend([False] * (L-len(masked_entry)))
    full = torch.tensor(full, dtype=torch.long)
    mask = torch.tensor(mask, dtype = torch.bool)
    input_ids = full[:,:-1]
    labels = full[:,1:]
    response_mask = mask[:,1:]
    output = {'input_ids' : input_ids, 'labels': labels, 'response_mask': response_mask}
    return output



def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy (in nats) of the softmax distribution over the last dimension.

    logits: (..., V)  ->  returns (...,)
    Must be numerically stable: logits with magnitude ~1e3 must not produce nan/inf.
    """
    # TODO: your code here
    #compute per token entropy, not total entropy
    probabilities = torch.softmax(logits, dim=-1)
    logs = torch.log_softmax(logits, dim=-1)


    return -torch.sum(probabilities * logs, dim=-1)


def get_response_log_probs(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """Per-token log p(labels[b, t] | input_ids[b, :t+1]) under ``model``.

    Call the model as ``model(input_ids).logits`` (shape (B, T, V)).
    Returns {"log_probs": (B, T)} and, if requested, {"token_entropy": (B, T)}
    (the entropy of the next-token distribution at every position; use
    compute_entropy).  Compute log-probabilities in float32.
    """
    # TODO: your code here
    logits = model(input_ids).logits
    log_probs = torch.log_softmax(logits, dim = -1,dtype = torch.float32).gather(dim = -1, index = labels.unsqueeze(-1)).squeeze(-1)
    if return_token_entropy:
        token_entropy = compute_entropy(logits)
        return {'log_probs': log_probs, 'token_entropy': token_entropy}
    return {'log_probs': log_probs}
    


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: Optional[int] = None) -> torch.Tensor:
    """Mean of ``tensor`` over the elements where ``mask`` is nonzero.

    dim=None averages over everything (returns a scalar); otherwise averages along
    ``dim``.  ``mask`` has the same shape as ``tensor`` and may be bool or numeric.
    You may assume every slice being averaged has at least one unmasked element.
    """
    # TODO: your code here
    mask = (mask != 0).to(dtype = tensor.dtype)
    masked_tensor = tensor * mask
    num_ele = torch.sum(mask, dim = dim)
    masked_sum = torch.sum(masked_tensor, dim = dim) 
    return masked_sum/num_ele


def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    normalize_constant: float,
    dim: Optional[int] = None,
) -> torch.Tensor:
    """Sum of ``tensor`` over unmasked elements, divided by ``normalize_constant``.

    dim=None sums over everything (returns a scalar); otherwise sums along ``dim``.
    """
    # TODO: your code here
    masked_tensor = tensor * mask
    masked_sum = torch.sum(masked_tensor, dim = dim)
    return masked_sum / normalize_constant
