import json


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def distribution(values):
    values = list(values)
    return {"count": len(values), "p50": percentile(values, 50),
            "p99": percentile(values, 99), "max": max(values, default=None)}


def summarize_steps(records):
    result = {}
    for name, is_prefill in (("prefill", True), ("decode", False)):
        group = [r for r in records if r.is_prefill == is_prefill]
        if not group:
            result[name] = {"count": 0, "gpu_busy": None}
            continue
        # TODO learner: compute time-weighted GPU span / wall.
        total_wall = sum(r.wall for r in group)
        total_gpu = sum(r.gpu_forward + r.gpu_sample for r in group)
        gpu_busy = total_gpu / total_wall if total_wall > 0 else 0.0
        result[name] = {"count": len(group), "gpu_busy": gpu_busy}
        for field in ("wall", "cpu_schedule", "cpu_prepare", "cpu_launch",
                      "cpu_sample_wait", "cpu_postprocess", "gpu_forward", "gpu_sample"):
            result[name][field] = distribution(getattr(r, field) for r in group)
    return result


def summarize_requests(records):
    return {"completed": len(records),
            "ttft_seconds": distribution(r.ttft for r in records),
            "tbt_seconds": distribution(t for r in records for t in r.tbt),
            "preemptions_completed_requests": sum(r.num_preemptions for r in records)}


def format_report(report):
    return json.dumps(report, indent=2, ensure_ascii=False)
