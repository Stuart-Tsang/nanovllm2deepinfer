from contextlib import contextmanager
import json
import os
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from bench.metrics import summarize_steps
from bench.run import drive
from bench.workloads import Request, SCENARIOS, make_workload


class FakeEngine:
    def __init__(self):
        self.pending = []
        self.arrivals = []
        self.steps = 0

    def add_request(self, tokens, params):
        self.arrivals.append((tokens[0], self.steps))
        self.pending.append(params.max_tokens)

    def is_finished(self):
        return not self.pending

    def step(self):
        assert self.pending, "must not call step() on an idle engine"
        self.steps += 1
        self.pending = [n - 1 for n in self.pending if n > 1]


def test_drive_inserts_at_virtual_step_and_skips_idle():
    engine = FakeEngine()
    labels = []

    @contextmanager
    def step_range(name):
        labels.append(name)
        yield

    elapsed = drive(engine, [Request(4, [20], 1), Request(2, [10], 1)],
                    params_factory=SimpleNamespace, step_range=step_range)
    assert elapsed >= 0
    assert engine.arrivals == [(10, 0), (20, 1)]
    assert labels == ["step 2", "step 4"]


@pytest.mark.parametrize("limit", [0, 2])
def test_drive_limit_counts_executed_steps(limit):
    engine = FakeEngine()
    drive(engine, [Request(10, [1], 8)], num_steps=limit,
          params_factory=SimpleNamespace)
    assert engine.steps == limit
    assert engine.arrivals == ([] if limit == 0 else [(1, 0)])


def test_drive_empty():
    engine = FakeEngine()
    assert drive(engine, [], params_factory=SimpleNamespace) >= 0
    assert engine.steps == 0


def test_gpu_busy_is_time_weighted():
    rows = [SimpleNamespace(is_prefill=False, wall=wall, gpu_forward=gpu,
                            gpu_sample=0, cpu_schedule=0, cpu_prepare=0,
                            cpu_launch=0, cpu_sample_wait=0, cpu_postprocess=0)
            for wall, gpu in [(0.030, 0.030), (0.010, 0.002)]]
    assert summarize_steps(rows)["decode"]["gpu_busy"] == pytest.approx(0.8)


def test_workloads_reproducible():
    for scenario in SCENARIOS:
        assert make_workload(scenario, 7) == make_workload(scenario, 7)
    mixed = make_workload("mixed_long_short")
    assert sum(r.arrival_step == 0 for r in mixed) == 128
    assert [r.arrival_step for r in mixed if r.arrival_step] == list(range(100, 500, 20))
    for scenario in SCENARIOS:
        assert make_workload(scenario, 7) != make_workload(scenario, 8)


def test_greedy_match():
    from bench.correctness import greedy_match
    assert greedy_match([1, 2, 8, 4], [1, 2, 3, 4]) == 2
    assert greedy_match([1, 2], [1, 2, 3]) == 2
    assert greedy_match([1, 2, 3], [1, 2]) == 2
    assert greedy_match([], [1]) == 0
    assert greedy_match([9], [1]) == 0


def test_teacher_forced_nll():
    torch = pytest.importorskip("torch")
    from bench.correctness import teacher_forced_nll
    logits = torch.tensor([[[0., 0., 0., 0.], [0., 0., 0., 0.],
                            [0., 0., 3., 0.], [0., 0., 0., 2.],
                            [8., 0., 0., 0.]]], dtype=torch.bfloat16)

    class FakeModel:
        device = torch.device("cpu")

        def __call__(self, input_ids):
            assert input_ids.tolist() == [[0, 1, 0, 2, 3]]
            return SimpleNamespace(logits=logits)

    expected = -(logits[0, 2].float().log_softmax(-1)[2]
                 + logits[0, 3].float().log_softmax(-1)[3]).item() / 2
    assert teacher_forced_nll(FakeModel(), [0, 1, 0], [2, 3]) == pytest.approx(expected)


def test_compare():
    from bench.correctness import compare
    baseline = [{"prompt": "a", "greedy_match": 24, "nll": 0.5}] * 2
    # An individual sample can have zero prefix match: assess the mean.
    good = [{"prompt": "a", "greedy_match": 0, "nll": 0.5},
            {"prompt": "a", "greedy_match": 24, "nll": 0.7}]
    assert compare(good, baseline) == []
    assert len(compare([{"prompt": "a", "greedy_match": 0, "nll": 0.5}] * 2, baseline)) == 1
    assert len(compare([{"prompt": "a", "greedy_match": 24, "nll": 1.0}] * 2, baseline)) == 1
    assert len(compare([{"prompt": "a", "greedy_match": 0, "nll": 1.0}] * 2, baseline)) == 2


def make_step(**kwargs):
    from nanovllm.engine.stats import StepRecord
    fields = dict(is_prefill=False, num_seqs=2, num_tokens=2, wall=0.010,
                  cpu_schedule=0.001, cpu_prepare=0.001, cpu_launch=0.001,
                  cpu_sample_wait=0.006, cpu_postprocess=0.001,
                  gpu_forward=0.006, gpu_sample=0.002)
    fields.update(kwargs)
    return StepRecord(**fields)


def test_gpu_busy():
    assert make_step().gpu_busy == pytest.approx(0.8)
    assert make_step(gpu_forward=0, gpu_sample=0).gpu_busy == 0


def test_request_record():
    from nanovllm.engine.stats import RequestRecord
    record = RequestRecord(0, 10, 3, 1.0, [1.5, 1.6, 1.8], 0)
    assert record.ttft == pytest.approx(0.5)
    assert record.tbt == pytest.approx([0.1, 0.2])


def test_percentile():
    from bench.metrics import percentile
    assert percentile([4, 1, 3, 2], 50) == pytest.approx(2.5)
    assert percentile([4, 1, 3, 2], 0) == 1
    assert percentile([4, 1, 3, 2], 100) == 4
    assert percentile([7], 99) == 7
    assert percentile([], 50) is None


def test_summarize():
    from nanovllm.engine.stats import RequestRecord
    from bench.metrics import format_report, summarize_requests
    steps = summarize_steps([make_step(is_prefill=True), make_step(),
                             make_step(wall=0.030, gpu_forward=0.010, gpu_sample=0)])
    assert steps["prefill"]["count"] == 1
    assert steps["decode"]["count"] == 2
    assert steps["decode"]["gpu_busy"] == pytest.approx(0.45)
    assert steps["decode"]["wall"]["mean"] == pytest.approx(0.020)
    requests = summarize_requests([
        RequestRecord(0, 10, 3, 0.0, [1.0, 1.1, 1.3], 0),
        RequestRecord(1, 10, 2, 0.0, [2.0, 2.4], 2),
    ])
    assert requests["completed"] == 2
    assert requests["preemptions_completed_requests"] == 2
    assert requests["preempted_requests"] == 1
    assert requests["ttft_seconds"]["mean"] == pytest.approx(1.5)
    assert requests["tbt_seconds"]["max"] == pytest.approx(0.4)
    assert json.loads(format_report({"steps": steps, "requests": requests}))["requests"] == requests


def test_trace_roundtrip(tmp_path):
    from bench.trace import TraceWriter
    path = tmp_path / "nested" / "steps.jsonl"
    writer = TraceWriter(path)
    try:
        writer(make_step(seq_ids=[1, 2], finished=[2]))
        writer(make_step(is_prefill=True, preempted=[1]))
    finally:
        writer.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["seq_ids"] == [1, 2]
    assert rows[0]["finished"] == [2]
    assert rows[1]["is_prefill"] is True
    assert rows[1]["preempted"] == [1]


def test_warmup_uses_distinct_prompts():
    from bench.run import warmup

    class WarmupEngine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.prompts = []
            self.step_records = ["old"]
            self.request_records = ["old"]

        def add_request(self, tokens, params):
            self.prompts.append(list(tokens))
            super().add_request(tokens, params)

    engine = WarmupEngine()
    formal = [Request(0, [1] * 300, 8), Request(0, [2] * 600, 8)]
    warmup(engine, formal, SimpleNamespace)
    assert [len(p) for p in engine.prompts] == [300, 600, 300]
    assert engine.prompts[0] != formal[0].token_ids
    assert engine.prompts[1] != formal[1].token_ids
    assert formal[0].token_ids == [1] * 300
    assert engine.step_records == engine.request_records == []


@pytest.mark.parametrize("scenario", ["mixed_long_short", "kv_pressure", "many_small"])
def test_workload_lengths_match_reference(scenario):
    rng = Random(0)
    if scenario == "mixed_long_short":
        expected = [(rng.randint(100, 300), rng.randint(600, 1000), 0)
                    for _ in range(128)]
        expected += [(3072, 64, step) for step in range(100, 500, 20)]
    elif scenario == "kv_pressure":
        expected = [(rng.randint(256, 1024), rng.randint(768, 1024), 0)
                    for _ in range(512)]
    else:
        expected = [(rng.randint(16, 32), rng.randint(32, 64), 0)
                    for _ in range(512)]
    assert [(len(r.token_ids), r.max_tokens, r.arrival_step)
            for r in make_workload(scenario, 0)] == expected


def test_compare_rejects_different_prompts():
    from bench.correctness import compare
    baseline = [{"prompt": "a", "greedy_match": 32, "nll": 0.5},
                {"prompt": "b", "greedy_match": 32, "nll": 0.5}]
    assert compare(list(reversed(baseline)), baseline)
    assert compare(baseline[:1], baseline)
    assert compare([], [])


@pytest.fixture(scope="module")
def llm():
    torch = pytest.importorskip("torch")
    model = Path(os.environ.get("NANOVLLM_TEST_MODEL", str(Path.home() / "huggingface/Qwen3-0.6B")))
    if not torch.cuda.is_available() or not model.is_dir():
        pytest.skip("needs a GPU and Qwen3-0.6B")
    from nanovllm import LLM
    return LLM(str(model), max_model_len=4096, gpu_memory_utilization=0.5)


@pytest.mark.gpu
def test_step_records(llm):
    from nanovllm import SamplingParams
    llm.generate([[1] * 200, [2] * 300], SamplingParams(max_tokens=2), use_tqdm=False)
    llm.step_records.clear()
    llm.request_records.clear()
    llm.generate([[3] * 200, [4] * 300], SamplingParams(
        temperature=0.6, ignore_eos=True, max_tokens=16), use_tqdm=False)
    assert any(s.is_prefill for s in llm.step_records)
    assert any(not s.is_prefill for s in llm.step_records)
    cpu_fields = ("cpu_schedule", "cpu_prepare", "cpu_launch", "cpu_sample_wait", "cpu_postprocess")
    for step in llm.step_records:
        assert all(getattr(step, name) >= 0 for name in cpu_fields + ("gpu_forward", "gpu_sample"))
        assert 0 < step.gpu_forward < step.wall
        assert 0 < step.gpu_busy <= 1
        assert sum(getattr(step, name) for name in cpu_fields) <= step.wall * 1.01
    records = sorted(llm.request_records, key=lambda r: r.num_prompt_tokens)
    assert [r.num_prompt_tokens for r in records] == [200, 300]
    for record in records:
        assert record.num_output_tokens == len(record.token_times) == 16
        assert record.ttft > 0
        assert len(record.tbt) == 15 and all(t > 0 for t in record.tbt)
        assert record.num_preemptions == 0
    assert sum(len(s.finished) for s in llm.step_records) == 2
    assert llm.scheduler.finished == llm.scheduler.preempted == []


@pytest.mark.gpu
def test_drive_real_engine(llm):
    llm.step_records.clear()
    llm.request_records.clear()
    duration = drive(llm, [Request(0, [5] * 200, 8), Request(3, [6] * 300, 8)])
    assert duration > 0
    assert len(llm.request_records) == 2
    late = max(llm.request_records, key=lambda r: r.num_prompt_tokens).seq_id
    assert all(late not in s.seq_ids for s in llm.step_records[:3])
    assert any(late in s.seq_ids for s in llm.step_records[3:])
    assert sum(len(s.finished) for s in llm.step_records) == 2
    for record in llm.request_records:
        assert record.ttft > 0
        assert record.num_output_tokens == len(record.token_times) == 8
        assert len(record.tbt) == 7
