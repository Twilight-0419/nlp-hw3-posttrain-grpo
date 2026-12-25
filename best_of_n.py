"""Evaluate pass@N and Best@N on GSM8K using the zero-shot baseline."""

from __future__ import annotations

import argparse
from itertools import islice
import json
from math import inf, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from zero_shot import DEFAULT_OUTPUT, PROMPT_PATH, ROOT, load_examples

if TYPE_CHECKING:
    from vllm.outputs import CompletionOutput


SAMPLE_SIZES = (1, 4, 8, 16)
DEFAULT_RESULTS = ROOT / "results" / "best_of_n"


def load_baseline(path, examples, prompts, limit):
    with path.open(encoding="utf-8") as baseline_file:
        lines = (line for line in baseline_file if line.strip())
        baseline = [json.loads(line) for line in islice(lines, limit)]

    if len(baseline) != len(examples):
        raise ValueError(f"{path} has {len(baseline)} rows for {len(examples)} test examples")

    for index, (row, example, prompt) in enumerate(zip(baseline, examples, prompts), start=1):
        if (
            row.get("question") != example["question"]
            or row.get("ground_truth") != example["ground_truth"]
            or row.get("prompt") != prompt
        ):
            raise ValueError(f"Baseline row {index} does not match the GSM8K example and prompt")
        if not isinstance(row.get("response"), str) or row.get("reward") not in (0, 1):
            raise ValueError(f"Baseline row {index} must contain a response and a binary reward")
    return baseline


def mean_logprob(completion: CompletionOutput) -> float | None:
    if not completion.token_ids:
        return None
    total = completion.cumulative_logprob
    if total is None or not isfinite(total):
        raise ValueError(f"Candidate {completion.index} is missing a finite cumulative log probability")
    return total / len(completion.token_ids)


def print_metrics(metrics, total):
    print(f"{'N':>3}  {'pass@N':>8}  {'Best@N':>8}")
    for row in metrics:
        print(f"{row['n']:>3}  {row['pass_at_n']:>8.2%}  {row['best_at_n']:>8.2%}")
    print(f"GSM8K examples: {total}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Model ID or local model directory")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_OUTPUT, help="Zero-shot results JSONL")
    parser.add_argument("--baseline-only", action="store_true", help="Check N=1 locally without vLLM")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N examples")
    parser.add_argument("--batch-size", type=int, default=64, help="Prompts per generation batch")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS, help="New results directory")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    try:
        examples = load_examples(args.limit)
        template = PROMPT_PATH.read_text(encoding="utf-8").rstrip("\r\n")
        prompts = [template.format(question=example["question"]) for example in examples]
        baseline = load_baseline(args.baseline, examples, prompts, args.limit)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    total = len(examples)
    baseline_correct = sum(int(row["reward"]) for row in baseline)
    passed = {1: baseline_correct}
    best_correct = {1: baseline_correct}
    if args.baseline_only:
        accuracy = baseline_correct / total
        print_metrics([{"n": 1, "pass_at_n": accuracy, "best_at_n": accuracy}], total)
        return

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f"{output_dir} already exists. Choose a new --output-dir to keep that run.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams

    from data.drgrpo_grader import r1_zero_reward_fn

    new_sizes = SAMPLE_SIZES[1:]
    for n in new_sizes:
        passed[n] = best_correct[n] = 0

    sampling = {
        "n": SAMPLE_SIZES[-1],
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 1024,
        "stop": ["</answer>"],
        "include_stop_str_in_output": True,
        "logprobs": 0,
        "seed": 43,
    }
    sampling_params = SamplingParams(**sampling)
    llm = LLM(model=args.model, generation_config="vllm")

    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        run_dir = Path(temp_dir) / "run"
        run_dir.mkdir()
        with (run_dir / "generations.jsonl").open("w", encoding="utf-8", newline="\n") as output_file:
            for start in range(0, total, args.batch_size):
                stop = min(start + args.batch_size, total)
                batch_prompts = prompts[start:stop]
                requests = llm.generate(batch_prompts, sampling_params, use_tqdm=False)
                batch = zip(examples[start:stop], batch_prompts, baseline[start:stop], requests, strict=True)
                for example, prompt, zero_shot, request in batch:
                    completions = sorted(request.outputs, key=lambda output: output.index)
                    if [item.index for item in completions] != list(range(sampling["n"])):
                        raise ValueError("vLLM did not return all expected candidate indices")
                    means = [mean_logprob(item) for item in completions]
                    rank_scores = [score if score is not None else -inf for score in means]
                    # Select by the model score before computing any reward.
                    best_indices = {n: max(range(n), key=rank_scores.__getitem__) for n in new_sizes}
                    candidates = [
                        {
                            "index": item.index,
                            "response": item.text,
                            "finish_reason": item.finish_reason,
                            "token_count": len(item.token_ids),
                            "mean_logprob": score,
                            **r1_zero_reward_fn(item.text, example["ground_truth"]),
                        }
                        for item, score in zip(completions, means, strict=True)
                    ]
                    for n in new_sizes:
                        passed[n] += any(item["reward"] == 1 for item in candidates[:n])
                        best_correct[n] += candidates[best_indices[n]]["reward"] == 1

                    record = {
                        **example,
                        "prompt": prompt,
                        "zero_shot": {"response": zero_shot["response"], "reward": zero_shot["reward"]},
                        "candidates": candidates,
                        "best_indices": best_indices,
                    }
                    output_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                del batch, requests
                print(f"Evaluated {stop}/{total} questions", flush=True)

        metrics = [
            {
                "n": n,
                "pass_count": passed[n],
                "best_count": best_correct[n],
                "pass_at_n": passed[n] / total,
                "best_at_n": best_correct[n] / total,
            }
            for n in SAMPLE_SIZES
        ]
        summary = {
            "model": args.model,
            "samples": total,
            "baseline": str(args.baseline.resolve()),
            "sampling": sampling,
            "metrics": metrics,
        }
        (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        run_dir.rename(output_dir)

    print_metrics(metrics, total)
    print(f"Saved metrics and generations to {output_dir}")


if __name__ == "__main__":
    main()
