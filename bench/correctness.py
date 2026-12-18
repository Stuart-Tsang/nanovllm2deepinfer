"""HF-backed correctness checks. Run: python -m bench.correctness --help."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


PROMPTS = [
    "The capital of France is",
    "The first person to walk on the Moon was",
    "The largest planet in our solar system is",
    "Water freezes at a temperature of",
    "Explain why the sky is blue in one sentence:",
    "Write a Python function that adds two numbers:\n",
    "The sequence 2, 4, 6, 8 continues with",
    "Translate into English: 你好，世界。\n",
]


def greedy_match(actual, expected):
    """Number of consecutive equal tokens from the beginning."""
    matched = 0
    for actual_token, expected_token in zip(actual, expected):
        if actual_token != expected_token:
            break
        matched += 1
    return matched    


def teacher_forced_nll(model, prompt_ids, output_ids):
    """Mean negative log probability of output tokens, conditioned on prompt.

    Both ID arguments are nonempty Python lists. The HF model exposes .device
    and returns an object with .logits from model(input_ids=...).
    """
    import torch

    input_ids = torch.tensor(
        [prompt_ids + output_ids],
        dtype=torch.long,
        device=model.device,
    )

    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits
        start = len(prompt_ids) - 1
        output_logits = logits[0, start:start + len(output_ids)]
        log_probs = output_logits.float().log_softmax(dim=-1)

        targets = torch.tensor(
            output_ids, dtype=torch.long, device=model.device
        )
        selected = log_probs.gather(
            dim=-1, index=targets.unsqueeze(-1)
        ).squeeze(-1)

    return -selected.mean().item()


def compare(actual, expected):
    """Return failure messages; inputs are equally sized nonempty row lists.

    Each row has greedy_match and nll. Compare their means:
    greedy_match >= baseline * 0.5, nll <= baseline + 0.3.
    """
    failures = []

    actual_match = mean(r["greedy_match"] for r in actual)
    expected_match = mean(r["greedy_match"] for r in expected)
    if actual_match < expected_match * 0.5:
        failures.append(
            f"greedy_match mean: {actual_match:.3f} "
            f"< {expected_match * 0.5:.3f}"
        )

    actual_nll = mean(r["nll"] for r in actual)
    expected_nll = mean(r["nll"] for r in expected)
    if actual_nll > expected_nll + 0.3:
        failures.append(
            f"nll mean: {actual_nll:.6f} "
            f"> {expected_nll + 0.3:.6f}"
        )

    return failures


def measure(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nanovllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = [tokenizer.encode(text) for text in PROMPTS]
    engine = LLM(model_path, gpu_memory_utilization=0.5, max_model_len=4096)
    nano_outputs = engine.generate(prompts, SamplingParams(
        temperature=1e-3, max_tokens=32, ignore_eos=True), use_tqdm=False)
    hf = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16).to("cuda").eval()
    rows = []
    with torch.inference_mode():
        for text, prompt, nano in zip(PROMPTS, prompts, nano_outputs):
            ids = torch.tensor([prompt], dtype=torch.long, device=hf.device)
            output = hf.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=False, max_new_tokens=32, min_new_tokens=32,
                pad_token_id=tokenizer.eos_token_id)
            expected = output[0, len(prompt):].tolist()
            actual = nano["token_ids"]
            rows.append({"prompt": text, "output_ids": actual,
                         "hf_output_ids": expected, "text": nano["text"],
                         "greedy_match": greedy_match(actual, expected),
                         "nll": teacher_forced_nll(hf, prompt, actual)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(Path.home() / "huggingface/Qwen3-0.6B"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write")
    mode.add_argument("--golden")
    args = parser.parse_args()
    rows = measure(args.model)
    if any(not math.isfinite(r["nll"]) for r in rows):
        raise SystemExit("FAIL: non-finite NLL")
    report = {"model": str(Path(args.model).resolve()), "prompts": PROMPTS,
              "max_tokens": 32, "dtype": "bfloat16", "rows": rows}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Mean greedy_match={mean(r['greedy_match'] for r in rows):.3f}, "
          f"mean nll={mean(r['nll'] for r in rows):.6f}")
    if args.write:
        path = Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Baseline written: {path}")
        return
    baseline = json.loads(Path(args.golden).read_text())
    for key in ("prompts", "max_tokens", "dtype"):
        if baseline[key] != report[key]:
            raise SystemExit(f"FAIL: baseline {key} differs")
    if len(baseline["rows"]) != len(rows):
        raise SystemExit("FAIL: baseline sample count differs")
    failures = compare(rows, baseline["rows"])
    for failure in failures:
        print("FAIL:", failure)
    if failures:
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
