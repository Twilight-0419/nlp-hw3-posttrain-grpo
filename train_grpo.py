import gzip
import json
import os
import random
import time
from pathlib import Path

import torch
import typer

from data.drgrpo_grader import extract_boxed_answer, r1_zero_reward_fn
from grpo import (
    collate_tokens,
    compute_group_normalized_rewards,
    get_response_log_probs,
    grpo_microbatch_train_step,
)

ROOT = Path(__file__).resolve().parent
MATH_REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"


def examples(dataset, split, max_level):
    if dataset == "gsm8k":
        with (ROOT / "data" / dataset / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for i, row in enumerate(map(json.loads, stream)):
                yield i, row["question"], row["answer"].split("####")[-1].strip()
        return
    if dataset != "math":
        raise ValueError("dataset must be math or gsm8k")
    import pyarrow.parquet as pq

    path = ROOT / "data" / "math" / f"{split}.parquet"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "SevenAIGmbH/MATH-lighteval", f"data/{split}-00000-of-00001.parquet",
            revision=MATH_REVISION, repo_type="dataset",
        )
    for i, row in enumerate(pq.read_table(path).to_pylist()):
        if max_level < 5 and row["level"] not in [f"Level {k}" for k in range(1, max_level + 1)]:
            continue
        answer = extract_boxed_answer(row["solution"])
        if answer:
            yield i, row["problem"], answer


@torch.no_grad()
def sync_policy(policy, engine, lora):
    target = engine.llm_engine.model_executor.driver_worker.model_runner.model
    if lora:
        weights = (
            (name + ".weight", (layer.base_layer.weight + layer.get_delta_weight("default")).bfloat16())
            for name, layer in policy.get_base_model().named_modules()
            if hasattr(layer, "lora_A")
        )
    else:
        weights = ((name, value.bfloat16()) for name, value in policy.named_parameters())
    target.load_weights(weights)


def sample(engine, rows, template, n, temperature, max_tokens, seed, stop="</answer>"):
    from vllm import SamplingParams

    params = SamplingParams(
        n=n, temperature=temperature, top_p=1.0, top_k=-1, min_tokens=4,
        max_tokens=max_tokens, seed=seed, stop=[stop] if stop else None, include_stop_str_in_output=True,
    )
    prompts = [template.format(question=q) for _, q, _ in rows]
    outputs = engine.generate(prompts, params, use_tqdm=False)
    batch = []
    for (idx, question, gold), output in zip(rows, outputs, strict=True):
        if len(output.outputs) != n:
            raise RuntimeError("Incomplete rollout group")
        for result in output.outputs:
            batch.append({
                "id": idx, "question": question, "gold": gold, "response": result.text,
                "prompt_ids": list(output.prompt_token_ids), "tokens": list(result.token_ids),
                "length": len(result.token_ids), "finish": result.finish_reason,
            })
    return batch


def score_batch(batch, group_size, eps, use_std, reward_fn=r1_zero_reward_fn):
    scores = []

    def evaluate(response, gold):
        score = reward_fn(response, gold)
        scores.append(score)
        return score

    advantages, raw, stats = compute_group_normalized_rewards(
        evaluate, [x["response"] for x in batch], [x["gold"] for x in batch],
        group_size, eps, use_std,
    )
    for item, score in zip(batch, scores, strict=True):
        item.update(score)
    for key in ("reward", "format_reward", "answer_reward", "length"):
        stats[key] = sum(row[key] for row in batch) / len(batch)
    stats["count"] = len(batch)
    stats["truncated"] = sum(row["finish"] == "length" for row in batch)
    return advantages, raw, stats


def save_samples(path, batch):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in batch:
            record = {k: v for k, v in row.items() if k not in {"tokens", "prompt_ids"}}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def train_batch(policy, optimizer, batch, raw, advantages, pad_id, train_size,
                accumulation, epochs, loss_type, cliprange, rng, normalizer=None,
                log_probs_fn=get_response_log_probs):
    micro_size = train_size // accumulation
    indices = list(range(len(batch)))
    indices.sort(key=lambda i: len(batch[i]["prompt_ids"]) + batch[i]["length"])
    chunks = []
    for start in range(0, len(batch), micro_size):
        ids = indices[start:start + micro_size]
        tokens = collate_tokens(
            [batch[i]["prompt_ids"] for i in ids], [batch[i]["tokens"] for i in ids], pad_id
        )
        tokens = {k: v.cuda() for k, v in tokens.items()}
        old = None
        if loss_type in ("grpo_clip", "grpo_no_clip"):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                old = log_probs_fn(policy, tokens["input_ids"], tokens["labels"])["log_probs"]
        chunks.append((tokens, raw[ids].cuda(), advantages[ids].cuda(), old))

    policy.train()
    for epoch in range(epochs):
        rng.shuffle(chunks)
        for start in range(0, len(chunks), accumulation):
            optimizer.zero_grad(set_to_none=True)
            totals = torch.zeros(4, device="cuda")
            for tokens, rewards, adv, old in chunks[start:start + accumulation]:
                mask = tokens["response_mask"]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = log_probs_fn(
                        policy, tokens["input_ids"], tokens["labels"], return_token_entropy=True
                    )
                loss, info = grpo_microbatch_train_step(
                    output["log_probs"], mask, accumulation, loss_type, rewards, adv, old, cliprange,
                    normalizer,
                )
                totals[0] += loss
                totals[1] += (output["token_entropy"] * mask).sum()
                totals[2] += mask.sum()
                if "clipped" in info:
                    totals[3] += (info["clipped"] & mask).sum()
                del output
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss, entropy, count, clipped = totals.tolist()
            stats = {"epoch": epoch + 1, "loss": loss, "grad_norm": norm.item(), "entropy": entropy / count}
            if loss_type == "grpo_clip":
                stats["clip_fraction"] = clipped / count
            yield stats
    optimizer.zero_grad(set_to_none=True)
    policy.eval()


def main(
    model: str = "Qwen/Qwen3-0.6B",
    output_dir: Path = Path("results/grpo"),
    dataset: str = "math",
    steps: int = 200,
    learning_rate: float = 1e-5,
    rollout_batch_size: int = 256,
    group_size: int = 8,
    train_batch_size: int = 256,
    gradient_accumulation_steps: int = 128,
    epochs_per_rollout_batch: int = 1,
    loss_type: str = "reinforce_with_baseline",
    use_std_normalization: bool = True,
    advantage_eps: float = 1e-6,
    cliprange: float = 0.2,
    temperature: float = 1.0,
    max_tokens: int = 1024,
    validation_size: int = 1024,
    eval_every: int = 10,
    max_train_level: int = 5,
    gpu_memory_utilization: float = 0.38,
    lora_rank: int = 0,
    seed: int = 42,
    initial_validation: Path | None = None,
):
    config = dict(locals())
    if min(steps, group_size, train_batch_size, gradient_accumulation_steps, rollout_batch_size,
           epochs_per_rollout_batch, validation_size, eval_every) < 1:
        raise ValueError("Batch sizes, steps and epoch counts must be positive")
    if (rollout_batch_size % group_size or rollout_batch_size % train_batch_size
            or train_batch_size % gradient_accumulation_steps or train_batch_size < group_size):
        raise ValueError("Incompatible rollout, group, training or accumulation sizes")
    off_policy = train_batch_size < rollout_batch_size or epochs_per_rollout_batch > 1
    if off_policy != (loss_type == "grpo_clip"):
        raise ValueError("Use grpo_clip only for multiple updates per rollout and vice versa")
    if loss_type not in ("reinforce_with_baseline", "no_baseline", "grpo_clip"):
        raise ValueError("Invalid loss_type")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    os.environ["VLLM_USE_V1"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    from transformers import AutoModelForCausalLM
    from vllm import LLM

    started = time.monotonic()
    rng = random.Random(seed)
    train = list(examples(dataset, "train", max_train_level))
    valid = list(examples(dataset, "test", 5))
    validation = random.Random(seed).sample(valid, validation_size)
    template = (ROOT / "data/r1_zero.prompt").read_text(encoding="utf-8").strip()
    output_dir.mkdir(parents=True)
    config.update(train_pool=len(train), test_pool=len(valid), math_revision=MATH_REVISION)
    (output_dir / "config.json").write_text(json.dumps(config, default=str, indent=2))
    print(config, flush=True)
    torch.manual_seed(seed)
    engine = LLM(
        model=model, dtype="bfloat16", seed=seed, generation_config="vllm",
        gpu_memory_utilization=gpu_memory_utilization, max_model_len=4096,
        max_num_seqs=96, enable_prefix_caching=False, disable_log_stats=True,
    )
    pad_id = engine.get_tokenizer().pad_token_id
    policy = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16 if lora_rank else torch.float32, attn_implementation="sdpa"
    ).cuda()
    if lora_rank:
        from peft import LoraConfig, get_peft_model

        policy = get_peft_model(policy, LoraConfig(
            r=lora_rank, lora_alpha=2 * lora_rank, target_modules="all-linear", task_type="CAUSAL_LM",
        ))
        policy.print_trainable_parameters()
    policy.eval()
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=learning_rate,
        weight_decay=0.0, betas=(0.9, 0.95), fused=True,
    )
    update = 0
    best = -1

    def log(kind, **metrics):
        record = dict(kind=kind, step=step, update=update, seconds=round(time.monotonic() - started, 2), **metrics)
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (output_dir / "metrics.jsonl").open("a") as stream:
            stream.write(line + "\n")

    for step in range(steps + 1):
        if step:
            rows = rng.sample(train, rollout_batch_size // group_size)
            batch = sample(engine, rows, template, group_size, temperature, max_tokens, seed + step)
            adv, raw, stats = score_batch(batch, group_size, advantage_eps, use_std_normalization)
            save_samples(output_dir / f"train_{step:04d}.jsonl.gz", batch)
            stats["mixed_groups"] = int((adv.view(-1, group_size).abs().sum(1) > 0).sum())
            for metrics in train_batch(
                policy, optimizer, batch, raw, adv, pad_id, train_batch_size,
                gradient_accumulation_steps, epochs_per_rollout_batch, loss_type, cliprange, rng,
            ):
                update += 1
                log("train", **stats, **metrics)
            del batch
            sync_policy(policy, engine, lora_rank)
        if step % eval_every == 0 or step == steps:
            if step == 0 and initial_validation:
                previous = json.loads((initial_validation / "config.json").read_text())
                keys = ("model", "dataset", "temperature", "max_tokens", "seed", "validation_size")
                if any(previous[k] != config[k] for k in keys):
                    raise ValueError("Incompatible initial validation settings")
                with gzip.open(initial_validation / "validation_0000.jsonl.gz", "rt") as stream:
                    batch = [json.loads(line) for line in stream]
                if [(x["id"], x["question"], x["gold"]) for x in batch] != validation:
                    raise ValueError("Different validation questions")
            else:
                batch = sample(engine, validation, template, 1, temperature, max_tokens, seed)
            _, _, scores = score_batch(batch, 1, advantage_eps, False)
            save_samples(output_dir / f"validation_{step:04d}.jsonl.gz", batch)
            log("validation", **scores)
            del batch
            if scores["reward"] > best:
                best = scores["reward"]
                policy.save_pretrained(output_dir / "best")
                (output_dir / "best_step.txt").write_text(str(step))
    policy.save_pretrained(output_dir / "final")
    engine.get_tokenizer().save_pretrained(output_dir / "tokenizer")


if __name__ == "__main__":
    typer.run(main)
