"""Run with python -m bench.run; drive() is the learner's implementation."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from bench.metrics import format_report, summarize_requests, summarize_steps
from bench.trace import TraceWriter
from bench.workloads import SCENARIOS, make_workload


def drive(engine, requests, num_steps=None, *, params_factory=None, step_range=None):
    """Return elapsed wall seconds. Requests arrive at virtual step boundaries.

    params_factory(**kwargs): makes engine sampling parameters.
    step_range(name): context manager for an executed engine step.
    These are injected so the driver can be tested without torch or a GPU.
    """
    if params_factory is None:
        from nanovllm import SamplingParams
        params_factory = SamplingParams

    if step_range is None:
        step_range = lambda name: nullcontext()

    pending = sorted(requests, key=lambda r: r.arrival_step)
    index = 0
    arrival_step = 0
    executed_steps = 0
    start = perf_counter()
    while index < len(pending) or not engine.is_finished():
        if num_steps is not None and executed_steps >= num_steps:
            break

        while index < len(pending) and pending[index].arrival_step <= arrival_step:
            request = pending[index]
            engine.add_request(
                request.token_ids,
                params_factory(
                    temperature=0.6,
                    max_tokens=request.max_tokens,
                    ignore_eos=True,
                ),
            )
            index += 1

        if not engine.is_finished():
            with step_range(f"step {arrival_step}"):
                engine.step()
            executed_steps += 1

        arrival_step += 1

    return perf_counter() - start


def warmup(engine, requests, params_factory):
    for request in requests[:64]:
        engine.add_request(request.token_ids, params_factory(
            temperature=0.6, ignore_eos=True, max_tokens=2))
    while not engine.is_finished():
        engine.step()
    request = requests[0]
    engine.add_request(request.token_ids, params_factory(
        temperature=0.6, ignore_eos=True, max_tokens=2))
    while not engine.is_finished():
        engine.step()
    engine.step_records.clear()
    engine.request_records.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="steady_decode")
    parser.add_argument("--model", default=str(Path.home() / "huggingface/Qwen3-0.6B"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace")
    parser.add_argument("--json")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--enforce-eager", action="store_true")
    for flag, kind, default in (("max-num-seqs", int, 512),
                                ("max-num-batched-tokens", int, 16384),
                                ("max-model-len", int, 4096),
                                ("gpu-memory-utilization", float, 0.9),
                                ("tensor-parallel-size", int, 1)):
        parser.add_argument("--" + flag, type=kind, default=default)
    args = parser.parse_args()
    if args.num_steps is not None and args.num_steps < 0:
        parser.error("--num-steps must be nonnegative")

    import torch
    from nanovllm import LLM, SamplingParams

    requests = make_workload(args.scenario, args.seed)
    engine = LLM(args.model, **{key: getattr(args, key) for key in (
        "max_num_seqs", "max_num_batched_tokens", "max_model_len",
        "gpu_memory_utilization", "tensor_parallel_size", "enforce_eager")})
    warmup(engine, requests, SamplingParams)
    writer = TraceWriter(args.trace) if args.trace else None
    engine.trace = writer
    try:
        torch.cuda.profiler.start()
        try:
            elapsed = drive(engine, requests, args.num_steps,
                            params_factory=SamplingParams, step_range=torch.cuda.nvtx.range)
        finally:
            torch.cuda.profiler.stop()
    finally:
        engine.trace = None
        if writer:
            writer.close()

    # With --num-steps, request metrics describe completed requests only.
    report = {"scenario": args.scenario, "seed": args.seed,
              "gpu": torch.cuda.get_device_name(), "elapsed_seconds": elapsed,
              "step_limit": args.num_steps,
              "completed_output_tokens": sum(r.num_output_tokens for r in engine.request_records),
              "completed_output_tokens_per_second": sum(r.num_output_tokens for r in engine.request_records) / elapsed if elapsed else 0,
              "steps": summarize_steps(engine.step_records),
              "requests": summarize_requests(engine.request_records),
              "preemptions_all_steps": sum(len(s.preempted) for s in engine.step_records)}
    rendered = format_report(report)
    print(rendered)
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n")


if __name__ == "__main__":
    main()
