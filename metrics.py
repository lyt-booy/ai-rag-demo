"""轻量性能打点：请求耗时、状态码、业务阶段耗时与错误码计数，内存环形采样。"""
import math
import time
from collections import Counter, deque


def _percentile(ordered: list[float], p: int) -> float:
    """最近排位法百分位（样本量小时也稳定可用）。"""
    index = max(0, math.ceil(len(ordered) * p / 100) - 1)
    return round(ordered[index], 1)


def _latency_stats(samples) -> dict:
    if not samples:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "avg_ms": round(sum(ordered) / len(ordered), 1),
        "p50_ms": _percentile(ordered, 50),
        "p95_ms": _percentile(ordered, 95),
        "max_ms": round(ordered[-1], 1),
    }


class Metrics:
    def __init__(self, sample_limit: int = 1000):
        self._started_at = time.time()
        self._sample_limit = sample_limit
        self._latencies = deque(maxlen=sample_limit)
        self._stages: dict[str, deque] = {}
        self._by_status = Counter()
        self._by_path = Counter()
        self._errors = Counter()
        self._total = 0

    def record_http(self, path: str, status: int, duration_ms: float) -> None:
        self._total += 1
        self._by_status[str(status)] += 1
        self._by_path[path] += 1
        self._latencies.append(duration_ms)

    def record_stage(self, name: str, duration_ms: float) -> None:
        self._stages.setdefault(name, deque(maxlen=self._sample_limit)).append(duration_ms)

    def record_error(self, code: int) -> None:
        self._errors[str(code)] += 1

    def snapshot(self) -> dict:
        return {
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "http": {
                "total": self._total,
                "by_status": dict(self._by_status),
                "by_path": dict(self._by_path),
                "latency_ms": _latency_stats(self._latencies),
            },
            "stages": {name: _latency_stats(samples) for name, samples in self._stages.items()},
            "errors": {
                "total": sum(self._errors.values()),
                "by_code": dict(self._errors),
            },
        }
