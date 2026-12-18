from dataclasses import dataclass
from random import Random


@dataclass
class Request:
    arrival_step: int
    token_ids: list[int]
    max_tokens: int


SCENARIOS = ("steady_decode", "mixed_long_short", "kv_pressure", "many_small")


def make_workload(scenario: str, seed: int = 0) -> list[Request]:
    rng = Random(seed)

    def request(step, inputs, outputs):
        n = rng.randint(*inputs)
        return Request(step, [rng.randint(0, 10000) for _ in range(n)],
                       rng.randint(*outputs))

    if scenario == "steady_decode":
        # Match bench.py's RNG order: all prompts, then output lengths.
        prompts = [[rng.randint(0, 10000) for _ in range(rng.randint(100, 1024))]
                   for _ in range(256)]
        return [Request(0, ids, rng.randint(100, 1024)) for ids in prompts]
    if scenario == "mixed_long_short":
        initial = [request(0, (100, 256), (256, 512)) for _ in range(128)]
        return initial + [request(step, (3072, 3072), (64, 64))
                          for step in range(100, 300, 20)]
    if scenario == "kv_pressure":
        return [request(0, (100, 1024), (768, 1024)) for _ in range(512)]
    if scenario == "many_small":
        return [request(0, (16, 32), (32, 64)) for _ in range(512)]
    raise ValueError(f"Unknown scenario: {scenario}")
