from metrics import Metrics


def test_snapshot_aggregates_http_stages_and_errors():
    metrics = Metrics(sample_limit=5)
    for i, duration in enumerate([10, 20, 30, 40, 50]):
        metrics.record_http("/chat", 200 if i < 4 else 500, duration)
    metrics.record_stage("retrieval_ms", 12.0)
    metrics.record_stage("retrieval_ms", 18.0)
    metrics.record_error(40001)

    snapshot = metrics.snapshot()

    assert snapshot["http"]["total"] == 5
    assert snapshot["http"]["by_status"] == {"200": 4, "500": 1}
    assert snapshot["http"]["by_path"] == {"/chat": 5}
    assert snapshot["http"]["latency_ms"] == {
        "count": 5, "avg_ms": 30.0, "p50_ms": 30.0, "p95_ms": 50.0, "max_ms": 50.0,
    }
    assert snapshot["stages"]["retrieval_ms"]["count"] == 2
    assert snapshot["stages"]["retrieval_ms"]["avg_ms"] == 15.0
    assert snapshot["errors"] == {"total": 1, "by_code": {"40001": 1}}
    assert snapshot["uptime_seconds"] >= 0


def test_ring_buffer_limits_samples_but_keeps_counters():
    metrics = Metrics(sample_limit=3)
    for duration in [1, 2, 3, 4]:
        metrics.record_http("/chat", 200, duration)

    snapshot = metrics.snapshot()
    assert snapshot["http"]["total"] == 4
    assert snapshot["http"]["latency_ms"]["count"] == 3
    assert snapshot["http"]["latency_ms"]["max_ms"] == 4.0
