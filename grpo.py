from collections.abc import Callable

import torch


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    batch_size = len(rollout_responses)
    if batch_size != len(repeated_ground_truths):
        raise ValueError("Each rollout response needs a corresponding ground truth.")
    if group_size <= 0 or not batch_size or batch_size % group_size:
        raise ValueError("A batch must contain one or more complete groups.")
    if normalize_by_std and advantage_eps < 0:
        raise ValueError("advantage_eps must be nonnegative.")

    raw_rewards = torch.tensor(
        [
            reward_fn(response, truth)["reward"]
            for response, truth in zip(rollout_responses, repeated_ground_truths)
        ],
        dtype=torch.float32,
    )
    groups = raw_rewards.view(-1, group_size)
    if normalize_by_std and group_size > 1:
        std, mean = torch.std_mean(groups, dim=1, keepdim=True)
        scale = std + advantage_eps
        advantages = (groups - mean) / scale.masked_fill(scale == 0, 1.0)
    else:
        advantages = groups - groups.mean(dim=1, keepdim=True)

    metadata = {
        "reward_mean": raw_rewards.mean().item(),
        "reward_std": raw_rewards.std(correction=0).item(),
        "reward_min": raw_rewards.min().item(),
        "reward_max": raw_rewards.max().item(),
    }
    return advantages.flatten(), raw_rewards, metadata


def compute_naive_policy_gradient_loss(raw_rewards_or_advantages, policy_log_probs):
    return -raw_rewards_or_advantages.reshape(-1, 1).detach() * policy_log_probs


def compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange):
    if cliprange < 0:
        raise ValueError("cliprange must be nonnegative")
    weights = advantages.reshape(-1, 1).detach()
    ratios = (policy_log_probs - old_log_probs.detach()).exp()
    clipped = ratios.clamp(1 - cliprange, 1 + cliprange)
    loss = -torch.minimum(ratios * weights, clipped * weights)
    return loss, {"clipped": ratios.detach().ne(clipped.detach())}


def compute_grpo_no_clip_loss(advantages, policy_log_probs, old_log_probs):
    ratios = (policy_log_probs - old_log_probs.detach()).exp()
    return -ratios * advantages.detach().reshape(-1, 1), {}


def compute_policy_gradient_loss(
    policy_log_probs, loss_type, raw_rewards=None, advantages=None,
    old_log_probs=None, cliprange=None,
):
    loss_type = loss_type.lower().replace("-", "_")
    if loss_type == "grpo_no_clip":
        if advantages is None or old_log_probs is None:
            raise ValueError("grpo_no_clip needs advantages and old_log_probs")
        return compute_grpo_no_clip_loss(advantages, policy_log_probs, old_log_probs)
    if loss_type == "grpo_clip":
        if advantages is None or old_log_probs is None or cliprange is None:
            raise ValueError("grpo_clip needs advantages, old_log_probs and cliprange")
        return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    if loss_type not in ("no_baseline", "reinforce_with_baseline"):
        raise ValueError(f"Unknown loss type: {loss_type}")
    weights = raw_rewards if loss_type == "no_baseline" else advantages
    if weights is None:
        raise ValueError(f"Missing reward or advantage for {loss_type}")
    return compute_naive_policy_gradient_loss(weights, policy_log_probs), {}


def masked_mean(tensor, mask, dim=None):
    valid = mask.bool().expand_as(tensor)
    return tensor.masked_fill(~valid, 0).sum(dim=dim) / valid.sum(dim=dim).clamp_min(1)


def masked_normalize(tensor, mask, dim=None, normalize_constant=1.0):
    if normalize_constant <= 0:
        raise ValueError("normalize_constant must be positive")
    return tensor.masked_fill(~mask.bool(), 0).sum(dim=dim) / normalize_constant


def grpo_microbatch_train_step(
    policy_log_probs, response_mask, gradient_accumulation_steps, loss_type,
    raw_rewards=None, advantages=None, old_log_probs=None, cliprange=None,
    constant_normalize_factor=None,
):
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    per_token, metadata = compute_policy_gradient_loss(
        policy_log_probs, loss_type, raw_rewards, advantages, old_log_probs, cliprange
    )
    if constant_normalize_factor is None:
        per_response = masked_mean(per_token, response_mask, dim=-1)
    else:
        per_response = masked_normalize(per_token, response_mask, -1, constant_normalize_factor)
    loss = per_response.mean() / gradient_accumulation_steps
    if "clipped" in metadata:
        metadata["clip_fraction"] = masked_mean(metadata["clipped"].float(), response_mask)
    loss.backward()
    return loss.detach(), metadata


def collate_tokens(prompts, responses, pad_token_id):
    if not prompts or len(prompts) != len(responses) or not all(prompts):
        raise ValueError("Each response needs a nonempty prompt")
    sequences = [torch.tensor(p + r, dtype=torch.long) for p, r in zip(prompts, responses)]
    ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)
    positions = torch.arange(1, ids.shape[1])
    starts = torch.tensor(list(map(len, prompts)))[:, None]
    ends = torch.tensor(list(map(len, sequences)))[:, None]
    return {
        "input_ids": ids[:, :-1],
        "labels": ids[:, 1:],
        "response_mask": (positions >= starts) & (positions < ends),
    }


def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer):
    prompts = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    responses = tokenizer(output_strs, add_special_tokens=False)["input_ids"]
    return collate_tokens(prompts, responses, tokenizer.pad_token_id)


def compute_entropy(logits):
    values = logits.float()
    return values.logsumexp(-1) - (values.softmax(-1) * values).sum(-1)


def get_response_log_probs(model, input_ids, labels, return_token_entropy=False):
    logits = model(input_ids=input_ids, use_cache=False).logits
    log_probs = -torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    result = {"log_probs": log_probs}
    if return_token_entropy:
        with torch.no_grad():
            result["token_entropy"] = torch.cat(
                [compute_entropy(part) for part in logits.split(64, dim=1)], dim=1
            )
    return result
