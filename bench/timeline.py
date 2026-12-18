"""Short CPU/CUDA traces for Perfetto; profiler durations include tracing overhead."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from bench.run import warmup
from bench.workloads import SCENARIOS, make_workload


def record_steps(engine, count, path, label):
    import torch

    records = []
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
    ) as profiler:
        for index in range(count):
            if engine.is_finished():
                break
            with torch.profiler.record_function(f"{label} step {index}"):
                engine.step()
            records.append(engine.step_records[-1])
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(path))
    path.with_suffix(".steps.json").write_text(
        json.dumps([asdict(record) for record in records], indent=2) + "\n")
    print(f"Saved {path}; actual modes: " + ", ".join(
        "prefill" if record.is_prefill else "decode" for record in records))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="steady_decode")
    parser.add_argument("--model", default=str(Path.home() / "huggingface/Qwen3-0.6B"))
    parser.add_argument("--out-dir", default="out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    from nanovllm import LLM, SamplingParams

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    requests = make_workload(args.scenario, args.seed)
    engine = LLM(args.model, max_model_len=4096)
    warmup(engine, requests, SamplingParams)
    # Capture the initial burst only; later arrivals remain a bench.run experiment.
    for request in requests:
        if request.arrival_step == 0:
            engine.add_request(request.token_ids, SamplingParams(
                temperature=0.6, max_tokens=request.max_tokens, ignore_eos=True))
    record_steps(engine, args.steps, out / f"{args.scenario}_prefill.json", "prefill")
    # Reach steady decode outside the profiler. The first decode acts as warmup.
    while not engine.is_finished():
        engine.step()
        if not engine.step_records[-1].is_prefill:
            break
    if engine.is_finished():
        raise SystemExit("Workload ended before decode capture")
    record_steps(engine, args.steps, out / f"{args.scenario}_decode.json", "decode")


if __name__ == "__main__":
    main()
