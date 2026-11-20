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


def test_retrieve_returns_empty_when_collection_has_no_documents():
    col = StubCollection([], [])
    assert retrieve("问题", col, lambda text: [1.0, 0.0]) == []
