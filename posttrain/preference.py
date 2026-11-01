"""Part 3: preference optimization (DPO and IPO).

Implement every function marked TODO.  Tests: tests/test_preference.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sequence_log_probs(token_log_probs: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """log pi(y | x) for each sequence: the sum of token log-probs over response tokens.

    token_log_probs: (B, T); response_mask: (B, T)  ->  returns (B,)
    """
    # TODO: your code here
    return torch.sum(token_log_probs * response_mask, dim =- 1)


def preference_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
    loss_type: str = "dpo",
) -> tuple[torch.Tensor, dict]:
    """DPO / IPO loss on a batch of preference pairs.  All inputs have shape (B,).

    Let h = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected).

        loss_type == "dpo":  loss = mean_b[ -log sigmoid(beta * h) ]
        loss_type == "ipo":  loss = mean_b[ (h - 1 / (2 * beta))**2 ]
        anything else:       raise ValueError

    Do NOT call backward here.  Return (loss, metrics) where metrics is a dict of
    python floats (averaged over the batch):
        "chosen_reward":   mean of beta * (policy_chosen - ref_chosen)
        "rejected_reward": mean of beta * (policy_rejected - ref_rejected)
        "reward_margin":   mean of beta * h
        "reward_accuracy": fraction of pairs with h > 0 (strictly)
    """
    # TODO: your code here
    chosen_reward = beta * torch.mean(policy_chosen_logps - ref_chosen_logps)
    rejected_reward = beta * torch.mean(policy_rejected_logps - ref_rejected_logps)
    h = (policy_chosen_logps - ref_chosen_logps) - (policy_rejected_logps - ref_rejected_logps)
    reward_margin = beta * torch.mean(h)
    h_mask = torch.where(h>0, 1.0 ,0.0)
    reward_accuracy = torch.mean(h_mask)
    match loss_type:
        case "dpo":
            loss = torch.mean(-torch.nn.functional.logsigmoid(beta * h))
            return (loss, {'chosen_reward': chosen_reward, 'rejected_reward' : rejected_reward, 'reward_margin': reward_margin, 'reward_accuracy': reward_accuracy})

        case "ipo":
            loss = torch.mean((h - 1/(2*beta))**2)

            return (loss, {'chosen_reward': chosen_reward, 'rejected_reward' : rejected_reward, 'reward_margin': reward_margin, 'reward_accuracy': reward_accuracy})
        case _:
            raise ValueError("Unknown loss type")
