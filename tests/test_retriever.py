import logging
import math

from agents.retriever import retrieve


class StubCollection:
    def __init__(self, documents, embeddings):
        self.documents = documents
        self.embeddings = embeddings

    def query(self, query_embeddings, n_results, include):
        return {
            "documents": [self.documents[:n_results]],
            "embeddings": [self.embeddings[:n_results]],
            "distances": [[0.0] * min(n_results, len(self.documents))],
        }


class BrokenCollection:
    def query(self, query_embeddings, n_results, include):
        raise RuntimeError("chroma connection refused")


def test_retrieve_reranks_by_cosine_and_renumbers():
    col = StubCollection(["a", "b", "c"], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    events = []

    ranked = retrieve("问题", col, lambda text: [1.0, 0.0], top_k=3,
                      log_event=lambda *args, **kwargs: events.append((args, kwargs)),
                      request_id="rid-1")

    assert [d["text"] for d in ranked] == ["a", "c", "b"]
    assert [d["index"] for d in ranked] == [1, 2, 3]
    assert ranked[0]["score"] == 1.0
    assert ranked[1]["score"] == round(1 / math.sqrt(2), 4)
    assert ranked[2]["score"] == 0.0

    event_type, fields = events[0][0][0], events[0][1]
    assert event_type == "retrieval"
    assert fields["request_id"] == "rid-1"
    assert fields["chunks_found"] == 3


def test_retrieve_filters_by_similarity_threshold_and_renumbers():
    col = StubCollection(["a", "b", "c"], [[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]])

    ranked = retrieve("问题", col, lambda text: [1.0, 0.0], top_k=3, min_score=0.5)

    assert [d["text"] for d in ranked] == ["a", "b"]
    assert [d["index"] for d in ranked] == [1, 2]
    assert all(d["score"] >= 0.5 for d in ranked)


def test_retrieve_returns_distance_and_logs_per_chunk_scores():
    col = StubCollection(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
    events = []

    ranked = retrieve("问题", col, lambda text: [1.0, 0.0], top_k=2,
                      min_score=0.5, metric="cosine",
                      log_event=lambda event_type, **fields: events.append((event_type, fields)))

    assert [d["text"] for d in ranked] == ["a"]
    assert "distance" in ranked[0]
    event_type, fields = events[0]
    assert event_type == "retrieval"
    assert fields["metric"] == "cosine"
    assert fields["threshold"] == 0.5
    assert fields["chunks"] == [{"index": 1, "score": 1.0, "distance": 0.0}]


def test_retrieve_returns_empty_when_collection_has_no_documents():
    col = StubCollection([], [])
    assert retrieve("问题", col, lambda text: [1.0, 0.0]) == []


def test_retrieve_degrades_to_empty_list_on_vector_store_failure():
    events = []

    ranked = retrieve("问题", BrokenCollection(), lambda text: [1.0, 0.0],
                      log_event=lambda event_type, **fields: events.append((event_type, fields)),
                      request_id="rid-2")

    assert ranked == []
    event_type, fields = events[0]
    assert event_type == "retrieval_degraded"
    assert fields["request_id"] == "rid-2"
    assert fields["error"] == "RuntimeError"


def test_retrieve_logs_human_readable_timing(caplog):
    col = StubCollection(["a"], [[1.0, 0.0]])

    with caplog.at_level(logging.INFO, logger="rag"):
        retrieve("问题", col, lambda text: [1.0, 0.0])

    assert "Retriever 耗时" in caplog.text
    assert "召回 1 条" in caplog.text
