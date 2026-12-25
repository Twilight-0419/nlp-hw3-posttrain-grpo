"""Evaluate Qwen3-0.6B on GSM8K with the r1_zero prompt."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data" / "gsm8k" / "test.jsonl"
PROMPT_PATH = ROOT / "data" / "r1_zero.prompt"
DEFAULT_OUTPUT = ROOT / "results" / "zero_shot.jsonl"


def load_examples(limit: int | None) -> list[dict[str, str]]:
    examples = []
    with TEST_PATH.open(encoding="utf-8") as test_file:
        lines = (line for line in test_file if line.strip())
        for index, line in enumerate(islice(lines, limit), start=1):
            example = json.loads(line)
            _, separator, final_answer = example["answer"].rpartition("####")
            if not separator or not final_answer.strip():
                raise ValueError(f"GSM8K example {index} has no final answer after ####")
            example["ground_truth"] = final_answer.strip()
            examples.append(example)

    if not examples:
        raise ValueError(f"No examples found in {TEST_PATH}")
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="Qwen/Qwen3-0.6B", help="Model ID or local model directory"
    )
    parser.add_argument("--limit", type=int, help="Evaluate only the first N examples")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSONL path"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    from vllm import LLM, SamplingParams

    from data.drgrpo_grader import r1_zero_reward_fn

    examples = load_examples(args.limit)
    template = PROMPT_PATH.read_text(encoding="utf-8").rstrip("\r\n")
    prompts = [template.format(question=example["question"]) for example in examples]

    sampling_params = SamplingParams(
        n=1,
        temperature=1.0,
        top_p=1.0,
        max_tokens=1024,
        stop=["</answer>"],
        include_stop_str_in_output=True,
        seed=42,
    )
    llm = LLM(model=args.model, generation_config="vllm")
    outputs = llm.generate(prompts, sampling_params)

    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp_dir:
        temp_path = Path(temp_dir) / args.output.name
        with temp_path.open("w", encoding="utf-8", newline="\n") as output_file:
            for example, prompt, output in zip(examples, prompts, outputs, strict=True):
                completion = output.outputs[0]
                scores = r1_zero_reward_fn(completion.text, example["ground_truth"])
                counts[scores["format_reward"], scores["answer_reward"]] += 1
                record = {
                    **example,
                    "prompt": prompt,
                    "response": completion.text,
                    "finish_reason": completion.finish_reason,
                    **scores,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        temp_path.replace(args.output)

    total = len(examples)
    correct = counts[1, 1]
    formatted_wrong = counts[1, 0]
    unformatted = counts[0, 0]
    print(f"GSM8K examples: {total}")
    print(f"Pass@1: {correct / total:.2%} ({correct}/{total})")
    print(f"Format accuracy: {(correct + formatted_wrong) / total:.2%}")
    print(f"Correct format and answer: {correct}")
    print(f"Correct format, wrong answer: {formatted_wrong}")
    print(f"Invalid format: {unformatted}")
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
