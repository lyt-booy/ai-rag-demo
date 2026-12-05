"""检索参数扫描脚本的核心逻辑测试（不调用真实 API / 向量库）。"""
from scripts.tune_retrieval import _idf_table, _mock_score, simulate


def test_idf_weighted_score_rewards_keyword_match():
    idf, unseen = _idf_table([{"rag", "检索"}, {"天气"}])

    assert _mock_score({"rag"}, {"rag", "检索"}, idf, unseen) == 1.0
    assert _mock_score({"rag"}, {"天气"}, idf, unseen) == 0.0


def test_simulate_applies_top_k_and_threshold():
    cases = [{
        "question": "q",
        "docs": [
            {"score": 0.9, "relevant": True},
            {"score": 0.2, "relevant": False},
            {"score": 0.1, "relevant": False},
        ],
    }]

    rows = {(r["top_k"], r["threshold"]): r for r in simulate(cases)}

    assert rows[(2, 0.0)]["avg_retrieved"] == 2.0
    assert rows[(2, 0.0)]["evaluator_pass_rate"] == 0.5
    assert rows[(2, 0.3)]["avg_retrieved"] == 1.0
    assert rows[(2, 0.3)]["evaluator_pass_rate"] == 1.0
    assert rows[(6, 0.5)]["avg_retrieved"] == 1.0


def test_simulate_handles_empty_retrieval():
    rows = simulate([])

    assert all(r["avg_retrieved"] == 0.0 for r in rows)
    assert all(r["evaluator_pass_rate"] == 0.0 for r in rows)
