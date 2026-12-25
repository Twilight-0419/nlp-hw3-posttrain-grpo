import gzip
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import typer
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from data.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from train_grpo import ROOT, examples, sample, save_samples, score_batch, sync_policy, train_batch


@dataclass(frozen=True)
class Setup:
    lr: float
    loss: str = "reinforce_with_baseline"
    length: str = "masked_mean"
    std: bool = True
    epochs: int = 1
    batch: int = 256
    prompt: str = "r1_zero"


class FrozenHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, entropy):
        if weight.requires_grad:
            raise ValueError("FrozenHead requires a frozen output projection")
        flat = hidden.flatten(0, 1)
        targets = labels.flatten()
        chosen = torch.empty_like(targets, dtype=torch.float32)
        entropies = torch.zeros_like(chosen)
        grad = torch.empty_like(flat) if ctx.needs_input_grad[0] else None
        for start in range(0, len(flat), 256):
            sl = slice(start, start + 256)
            logits = torch.nn.functional.linear(flat[sl], weight)
            lp = logits.log_softmax(-1, dtype=torch.float32)
            chosen[sl] = lp.gather(1, targets[sl, None]).squeeze(1)
            if entropy or grad is not None:
                p = lp.exp()
                if entropy:
                    entropies[sl] = -(p * lp).sum(-1)
                if grad is not None:
                    grad[sl] = weight[targets[sl]] - p.to(weight.dtype) @ weight
        ctx.save_for_backward(grad)
        entropies = entropies.view_as(labels)
        ctx.mark_non_differentiable(entropies)
        return chosen.view_as(labels), entropies

    @staticmethod
    def backward(ctx, upstream, unused):
        grad, = ctx.saved_tensors
        return (grad.view(*upstream.shape, -1) * upstream.unsqueeze(-1)).to(grad.dtype), None, None, None


def score_tokens(policy, input_ids, labels, return_token_entropy=False):
    model = policy.get_base_model()
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    logp, entropy = FrozenHead.apply(hidden, model.lm_head.weight, labels, return_token_entropy)
    return {"log_probs": logp, "token_entropy": entropy}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Study:
    def __init__(self, root, model, micro, rank, seed, memory, interval, size, tokens, rollout):
        from vllm import LLM

        self.root = root
        self.micro = micro
        self.interval = interval
        self.rollout = rollout
        self.tokens = tokens
        self.seed = seed
        self.model = model
        self.rank = rank
        self.train = list(examples("gsm8k", "train", 5))
        self.valid = random.Random(seed).sample(list(examples("gsm8k", "test", 5)), size)
        self.engine = LLM(
            model=model, dtype="bfloat16", generation_config="vllm", seed=seed,
            gpu_memory_utilization=memory, max_model_len=2048, max_num_seqs=128,
            enable_prefix_caching=False, disable_log_stats=True,
        )
        self.pad = self.engine.get_tokenizer().pad_token_id
        torch.manual_seed(seed)
        base = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda()
        self.policy = get_peft_model(base, LoraConfig(
            r=rank, lora_alpha=rank * 2, target_modules="all-linear", task_type="CAUSAL_LM"
        ))
        self.params = [p for p in self.policy.parameters() if p.requires_grad]
        self.initial = [p.detach().clone() for p in self.params]
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine.get_tokenizer().save_pretrained(root / "tokenizer")

    def config(self, setting):
        return dict(**asdict(setting), model=self.model, dataset="gsm8k", seed=self.seed,
                    validation_size=len(self.valid), max_tokens=self.tokens, temperature=1.0,
                    lora_rank=self.rank, rollout=self.rollout, micro=self.micro, group_size=8,
                    interval=self.interval, cliprange=0.2)

    def validation(self, setting, step, template, grader, stop):
        cache = self.root / ("base_" + setting.prompt)
        path = cache / "validation_0000.jsonl.gz"
        if step == 0 and path.exists():
            expected = self.config(setting)
            previous = read_json(cache / "config.json")
            for key in ("prompt", "seed", "dataset", "temperature", "validation_size", "max_tokens", "model"):
                if previous[key] != expected[key]:
                    raise ValueError(f"Baseline mismatch: {key}")
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = list(map(json.loads, f))
            if [(r["id"], r["question"], r["gold"]) for r in data] != self.valid:
                raise ValueError("Inconsistent validation data")
            if not stop and any("</answer>" in x["response"] for x in data):
                raise ValueError("Inconsistent question-only stopping rule")
        else:
            data = sample(self.engine, self.valid, template, 1, 1.0, self.tokens, self.seed, stop)
        _, _, stats = score_batch(data, 1, 1e-6, False, grader)
        if step == 0 and not path.exists():
            cache.mkdir(exist_ok=True)
            write_json(cache / "config.json", self.config(setting))
            save_samples(path, data)
        return data, stats

    def run(self, name, setting, end, reference=None):
        path = self.root / name
        path.mkdir(exist_ok=True)
        config = self.config(setting)
        if (path / "config.json").exists() and read_json(path / "config.json") != config:
            raise ValueError(f"Refusing to mix runs: {name}")
        write_json(path / "config.json", config)
        state_path = path / "resume.pt"
        records = []
        update, start, elapsed = 0, 0, 0
        rng = random.Random(self.seed)
        optimizer = torch.optim.AdamW(self.params, lr=setting.lr, weight_decay=0.0,
                                      betas=(0.9, 0.95), fused=True)
        state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.exists() else {}
        with torch.no_grad():
            for p, value in zip(self.params, state.get("weights", self.initial), strict=True):
                p.copy_(value)
        if state:
            records = state["records"]
            update = records[-1]["update"]
            start = records[-1]["step"] + 1
            elapsed = records[-1]["seconds"]
            if start > end or state["stopped"]:
                return records
            rng.setstate(state["shuffle"])
            optimizer.load_state_dict(state["optimizer"])
            del state
        if self.rollout % setting.batch or setting.batch % self.micro or self.rollout % 8:
            raise ValueError("Incompatible batch sizes")
        self.policy.eval()
        sync_policy(self.policy, self.engine, True)
        template = (ROOT / "data" / (setting.prompt + ".prompt")).read_text(encoding="utf-8").strip()
        grader = r1_zero_reward_fn if setting.prompt == "r1_zero" else question_only_reward_fn
        stop = "</answer>" if setting.prompt == "r1_zero" else None
        normalizer = self.tokens if setting.length == "masked_normalize" else None
        base_time = time.monotonic()
        best = max((r["reward"] for r in records if r["kind"] == "validation"), default=-1)
        print("START", name, config, start, end, flush=True)

        def record(kind, **values):
            row = dict(kind=kind, step=step, update=update, seconds=round(
                elapsed + time.monotonic() - base_time, 3), **values)
            records.append(row)
            print(name, json.dumps(row, allow_nan=False), flush=True)

        for step in range(start, end + 1):
            if step:
                rows = random.Random(self.seed + step).sample(self.train, self.rollout // 8)
                batch = sample(self.engine, rows, template, 8, 1.0, self.tokens, self.seed + step, stop)
                adv, raw, stats = score_batch(batch, 8, 1e-6, setting.std, grader)
                save_samples(path / f"train_{step:04d}.jsonl.gz", batch)
                stats["mixed_groups"] = int(adv.view(-1, 8).abs().sum(1).gt(0).sum())
                loss = setting.loss
                if loss == "expert_iteration":
                    accepted_tokens = sum(row["length"] for row in batch if row["reward"] == 1)
                    if not accepted_tokens:
                        raise RuntimeError("No verified answers to imitate")
                    normalizer = accepted_tokens / self.rollout
                    stats["accepted_tokens"] = accepted_tokens
                    loss = "no_baseline"
                for metrics in train_batch(
                    self.policy, optimizer, batch, raw, adv, self.pad, setting.batch,
                    setting.batch // self.micro, setting.epochs, loss, 0.2, rng,
                    normalizer, score_tokens,
                ):
                    update += 1
                    record("train", **stats, **metrics)
                del batch
                sync_policy(self.policy, self.engine, True)
            if step % self.interval and step != end:
                continue
            data, metrics = self.validation(setting, step, template, grader, stop)
            if step:
                save_samples(path / f"validation_{step:04d}.jsonl.gz", data)
            else:
                base_time = time.monotonic()
            del data
            record("validation", **metrics)
            if metrics["reward"] > best:
                best = metrics["reward"]
                self.policy.save_pretrained(path / "best")
                write_json(path / "best_step.json", step)
            stopped = False
            if reference and step >= self.interval * 2 and step < end:
                ref = {x["step"]: x["reward"] for x in reference if x["kind"] == "validation"}
                last = [x for x in records if x["kind"] == "validation"][-2:]
                stopped = all(ref.get(r["step"], 0) - r["reward"] >= 0.05 for r in last)
            if step == end or stopped:
                self.policy.save_pretrained(path / "final")
            temp = path / "resume.tmp"
            torch.save(dict(records=records, weights=[p.detach() for p in self.params],
                            optimizer=optimizer.state_dict(), shuffle=rng.getstate(), stopped=stopped), temp)
            temp.replace(state_path)
            write_json(path / "metrics.json", records)
            write_json(path / "status.json", dict(step=step, end=end, stopped=stopped, best=best))
            if stopped:
                print("EARLY_STOP", name, step, flush=True)
                break
        return records

def extend_comparisons(study, pilot, focus):
    decisions = read_json(study.root / "decisions.json")

    def config(name):
        data = read_json(study.root / name / "config.json")
        return Setup(**{k: data[k] for k in Setup.__dataclass_fields__})

    selected = decisions["lr"]["selected"]
    ei = replace(config(selected), loss="expert_iteration", length="accepted_tokens")
    ei_end = min(focus, 2 * pilot)
    ei_dir = study.root / "expert_iteration"
    if not (
        (ei_dir / "metrics.json").exists()
        and read_json(ei_dir / "config.json") == study.config(ei)
        and read_json(ei_dir / "metrics.json")[-1]["step"] == ei_end
    ):
        study.run("expert_iteration", ei, ei_end)
    reference = read_json(study.root / decisions["std"]["selected"] / "metrics.json")
    by_length = study.run("fixed", config("fixed"), focus, reference)
    mean = study.run(selected, config(selected), focus, by_length)
    study.run("no_baseline", config("no_baseline"), focus, mean)
    for name in decisions["lr"]["names"]:
        if name != selected:
            study.run(name, config(name), focus, mean)
    write_json(study.root / "comparisons.json", {"complete": True})


def run_study(study, pilot, focus, stage):
    if stage == "extend":
        extend_comparisons(study, pilot, focus)
        return
    runs = {}
    settings = {}
    decisions = {}

    def run(name, setting, end=pilot, reference=None):
        settings[name] = setting
        runs[name] = study.run(name, setting, end, reference)
        return name

    def select(key, names, at=pilot):
        def score(name):
            return next(r["reward"] for r in runs[name] if r["kind"] == "validation" and r["step"] == at)
        best = max(names, key=score)
        decisions[key] = {"names": names, "selected": best, "step": at}
        write_json(study.root / "decisions.json", decisions)
        return best

    base = Setup(0.00015, batch=study.rollout)
    rates = [run(f"lr_{lr:g}", replace(base, lr=lr)) for lr in (0.00015, 0.00005, 0.00001)]
    lr_winner = select("lr", rates)
    if stage == "lr":
        return
    no_base = run("no_baseline", replace(settings[lr_winner], loss="no_baseline"))
    loss_winner = select("baseline", [lr_winner, no_base])
    fixed = run("fixed", replace(settings[loss_winner], length="masked_normalize"))
    length_winner = select("length", [loss_winner, fixed])
    standard = length_winner
    if settings[standard].loss == "no_baseline":
        standard = run("standard", replace(settings[standard], loss="reinforce_with_baseline"))
    centered = run("centered", replace(settings[standard], std=False))
    on = select("std", [standard, centered])
    if stage == "on":
        return
    candidates = []
    for epochs, divisor in ((1, 2), (1, 4), (2, 1), (2, 2)):
        batch = study.rollout // divisor
        cfg = replace(settings[on], epochs=epochs, batch=batch, loss="grpo_clip")
        candidates.append(run(f"clip_e{epochs}_b{batch}", cfg))
    select("broad", candidates)
    if stage == "broad":
        return
    def pilot_score(name):
        return next(r["reward"] for r in runs[name] if r["kind"] == "validation" and r["step"] == pilot)
    finalists = sorted(candidates, key=pilot_score, reverse=True)[:2]
    run(on, settings[on], focus)
    run(finalists[0], settings[finalists[0]], focus)
    run(finalists[1], settings[finalists[1]], focus, runs[finalists[0]])
    complete = [n for n in finalists if runs[n][-1]["step"] == focus]
    winner = select("focus", complete, focus)
    run("no_clip", replace(settings[winner], loss="grpo_no_clip"), focus, runs[winner])
    run("question_only", replace(settings[winner], prompt="question_only"), focus, runs[winner])
    if stage == "all":
        extend_comparisons(study, pilot, focus)
    write_json(study.root / "complete.json", {"winner": winner, "finished": list(runs)})


def main(
    root: Path = Path("results/task6"), model: str = "Qwen/Qwen3-0.6B",
    micro: int = 2, rank: int = 8, seed: int = 42, memory: float = 0.44,
    interval: int = 10, size: int = 1024, tokens: int = 1024, rollout: int = 256,
    pilot: int = 10, focus: int = 200, stage: str = "all",
):
    os.environ.update(VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_NO_USAGE_STATS="1", TOKENIZERS_PARALLELISM="false")
    if not 0 < pilot <= min(50, focus) or pilot % interval:
        raise ValueError("Use a pilot of at most 50 steps aligned to the evaluation interval")
    study = Study(root, model, micro, rank, seed, memory, interval, size, tokens, rollout)
    run_study(study, pilot, focus, stage)


if __name__ == "__main__":
    typer.run(main)
