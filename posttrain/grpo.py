"""Part 4: RL with verifiable rewards (GRPO / RLOO / Dr. GRPO variants).

Implement every function marked TODO.  Tests: tests/test_grpo.py
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch


def compute_group_advantages(
    raw_rewards: Sequence[float] | torch.Tensor,
    group_size: int,
    baseline: str = "mean",
    normalize_by_std: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Turn raw rewards into per-response advantages, one group per prompt.

    raw_rewards has length N = num_prompts * group_size and is ordered so that
    responses [g*group_size : (g+1)*group_size] belong to prompt g.

    For response i in a group with rewards r_1..r_G:
        baseline == "mean": b_i = mean_j r_j                     (GRPO)
        baseline == "loo":  b_i = (sum_{j != i} r_j) / (G - 1)   (RLOO, leave-one-out)
        A_i = r_i - b_i
    If normalize_by_std: A_i = A_i / (std_G + eps), where std_G is the POPULATION
    standard deviation of the group's raw rewards (divide by G, not G - 1).

    Returns a float32 tensor of shape (N,).
    """
    # TODO: your code here
    # advantages = []
    # num_groups = len(raw_rewards)//group_size
    #
    # for group_num in range(num_groups):
    #     group_rewards = []
    #     for i in range(group_num * group_size, group_num * group_size + group_size):
    #         group_rewards.append(raw_rewards[i])
    #     group_rewards = torch.tensor(group_rewards)
    #     mean = torch.mean(group_rewards)
    #     stdev = torch.std(group_rewards, correction = 0)
    #
    #     for reward in group_rewards:
    #         b_i = mean
    #         if (baseline == "loo"):
    #             b_i = (mean * group_size - reward)/ (group_size - 1)
    #         a_i =  reward - b_i
    #         if (normalize_by_std):
    #             a_i = a_i/(stdev +eps )
    #         advantages.append(a_i)
    rewards = torch.as_tensor(raw_rewards, dtype = torch.float32)
    rewards_as_tensor = rewards.view(-1 , group_size)
    if baseline == "mean":
        b = rewards_as_tensor.mean(dim = -1, keepdim = True)
    elif baseline == "loo":
        b = (rewards_as_tensor.sum(dim =-1, keepdim = True)  - rewards_as_tensor)/(group_size -1)
    else: 
        raise ValueError ("Not a valid baseline")
    advantages = rewards_as_tensor - b
    if (normalize_by_std):
        advantages = advantages / (rewards_as_tensor.std(dim = -1, keepdim = True, correction = 0) + eps)
    return advantages.flatten()




def per_token_policy_loss(
    policy_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: Optional[torch.Tensor] = None,
    loss_type: str = "grpo_clip",
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    """Per-token policy-gradient loss (to be MINIMIZED).

    policy_log_probs: (B, T); advantages: (B,) broadcast over tokens; old_log_probs: (B, T)

        loss_type == "pg":         loss[b,t] = -A[b] * logp[b,t]         (old_log_probs ignored)
        loss_type == "grpo_clip":  ratio = exp(logp - old_logp)
                                   loss[b,t] = -min(ratio * A[b], clip(ratio, 1-eps, 1+eps) * A[b])

    Return (loss (B, T), {"clipped": BoolTensor (B, T)}) where "clipped" is True exactly
    where the clipped term is STRICTLY smaller than the unclipped term (always False for "pg").
    """
    # TODO: your code here
    clipped = torch.zeros_like(policy_log_probs, dtype=torch.bool)
    old_log_probs = torch.as_tensor(old_log_probs, dtype = torch.float32)
    advantages = advantages.unsqueeze(-1)
    match loss_type: 
        case "pg":
            loss = - advantages * policy_log_probs
        case "grpo_clip":
            ratio = torch.exp(policy_log_probs - old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1-clip_eps, 1+clip_eps)
            surr1 = ratio * advantages
            surr2 = clipped_ratio * advantages
            clipped = surr2 < surr1
            loss = - torch.min(surr1,surr2)
        case _:
            raise ValueError("not a valid loss type")
    return (loss, {"clipped": clipped})


def aggregate_loss(
    per_token_loss: torch.Tensor,
    response_mask: torch.Tensor,
    aggregation: str = "seq_mean",
    normalize_constant: Optional[float] = None,
) -> torch.Tensor:
    """Reduce a (B, T) per-token loss to a scalar using only response tokens.

        "seq_mean":   average over each sequence's response tokens, then over the batch
                      (original GRPO; a sequence with zero response tokens contributes 0)
        "token_mean": sum over all response tokens / total number of response tokens
                      (DAPO-style)
        "constant":   sum over all response tokens / (B * normalize_constant)
                      (Dr. GRPO-style; normalize_constant is e.g. the max generation length)
    """
    
    # TODO: your code here
    response_tokens = per_token_loss * response_mask
    match aggregation:
        case "seq_mean":
            seq_sum = torch.sum(response_tokens, dim =-1)
            seq_size = torch.sum(response_mask, dim =-1)
            safe_division = torch.where(seq_size == 0, 0, seq_sum/seq_size)
            batch_sum = torch.sum(safe_division, dim = -1)
            batch_size = torch.sum(seq_size != 0)
            return batch_sum / batch_size
        case "token_mean":

            seq_sum = torch.sum(response_tokens, dim =-1)
            seq_size = torch.sum(response_mask, dim =-1)
            batch_sum = torch.sum(seq_sum)
            batch_size = torch.sum(seq_size)
            return batch_sum / batch_size
        case "constant":
            seq_sum = torch.sum(response_tokens, dim =-1)
            batch_avg = torch.mean(seq_sum)
            return batch_avg / normalize_constant
        case _:
            raise ValueError("invalid aggregation type")


def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: str = "grpo_clip",
    old_log_probs: Optional[torch.Tensor] = None,
    clip_eps: float = 0.2,
    aggregation: str = "seq_mean",
    normalize_constant: Optional[float] = None,
) -> tuple[torch.Tensor, dict]:
    """One RL micro-batch: per-token loss -> aggregate -> divide by grad-accum -> backward().

    Return (loss, {"clip_fraction": python float}) where ``loss`` is the scaled scalar
    you called backward on and clip_fraction is the fraction of RESPONSE tokens whose
    "clipped" flag is True (0.0 if there are no response tokens).
    """
    # TODO: your code here
    per_token_loss, clip_dict = per_token_policy_loss(policy_log_probs, advantages,old_log_probs, loss_type,clip_eps)
    loss = aggregate_loss(per_token_loss, response_mask, aggregation, normalize_constant) / gradient_accumulation_steps
    loss.backward()
    num_response_tokens = torch.sum(response_mask)
    if (num_response_tokens == 0):
        clip_fraction = 0
    else:
        clip_fraction = (torch.sum(clip_dict['clipped'].float() * response_mask)/ num_response_tokens).item()
    return (loss, {'clip_fraction': clip_fraction})
    
