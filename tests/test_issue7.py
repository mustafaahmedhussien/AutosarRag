"""Regression tests for issue #7: empty BM25 store and malformed agent tool arguments."""
import pytest

import agent
import retrieve


class _FakeClient:
    """Stands in for QdrantClient: scroll() returns the given points in one page."""

    def __init__(self, points):
        self._points = points

    def scroll(self, *args, **kwargs):
        return self._points, None


class _Point:
    def __init__(self, pid, payload):
        self.id, self.payload = pid, payload


@pytest.fixture
def fresh_bm25(monkeypatch):
    """Reset retrieve's cached BM25 state for each test."""
    monkeypatch.setattr(retrieve, "_bm25", None)
    monkeypatch.setattr(retrieve, "_bm25_ids", [])
    monkeypatch.setattr(retrieve, "_bm25_payloads", [])


def test_empty_store_gives_clear_error(monkeypatch, fresh_bm25):
    monkeypatch.setattr(retrieve, "_get_client", lambda: _FakeClient([]))
    with pytest.raises(RuntimeError, match="ingest_structured.py"):
        retrieve.bm25_search("CanIf_RxIndication")


def test_store_with_only_stage1_chunks_gives_clear_error(monkeypatch, fresh_bm25):
    naive = [_Point(1, {"kind": "page", "text": "naive chunk"})]
    monkeypatch.setattr(retrieve, "_get_client", lambda: _FakeClient(naive))
    with pytest.raises(RuntimeError, match="No structured chunks"):
        retrieve.get_requirement("SWS_CANIF_00001")
    assert retrieve._bm25 is None and retrieve._bm25_ids == []   # no half-built state


def test_structured_chunks_with_no_searchable_tokens_give_clear_error(monkeypatch, fresh_bm25):
    stopword_only = [_Point(1, {"kind": "requirement", "req_id": "SWS_CANIF_00001",
                                "text": "the and of to"})]
    monkeypatch.setattr(retrieve, "_get_client", lambda: _FakeClient(stopword_only))
    with pytest.raises(RuntimeError, match="no searchable BM25 text"):
        retrieve.bm25_search("CanIf")
    assert retrieve._bm25 is None and retrieve._bm25_ids == [] and retrieve._bm25_payloads == []


def test_bm25_still_builds_from_structured_chunks(monkeypatch, fresh_bm25):
    kind = sorted(retrieve.CHUNK_KINDS)[0]
    pts = [_Point(1, {"kind": kind, "text": "CanIf_RxIndication is called", "req_id": "SWS_CANIF_00001"}),
           _Point(2, {"kind": kind, "text": "transmit buffer handling", "req_id": "SWS_CANIF_00002"}),
           _Point(3, {"kind": kind, "text": "controller mode switch", "req_id": "SWS_CANIF_00003"})]
    monkeypatch.setattr(retrieve, "_get_client", lambda: _FakeClient(pts))
    hits = retrieve.bm25_search("RxIndication")
    assert [h.id for h in hits] == ["1"]


def test_bm25_handles_mixed_stopword_and_searchable_chunks(monkeypatch, fresh_bm25):
    kind = sorted(retrieve.CHUNK_KINDS)[0]
    pts = [_Point(1, {"kind": kind, "text": "the and of", "req_id": "SWS_CANIF_00001"}),
           _Point(2, {"kind": kind, "text": "CanIf_RxIndication", "req_id": "SWS_CANIF_00002"}),
           _Point(3, {"kind": kind, "text": "transmit buffer handling", "req_id": "SWS_CANIF_00003"})]
    monkeypatch.setattr(retrieve, "_get_client", lambda: _FakeClient(pts))
    hits = retrieve.bm25_search("RxIndication")
    assert [h.id for h in hits] == ["2"]


@pytest.mark.parametrize("bad", ["five", None, [], {}])
def test_int_arg_falls_back_on_bad_values(bad):
    assert agent._int_arg({"top_k": bad}, "top_k", 5, 1, 8) == 5


def test_int_arg_clamps_and_accepts_numeric_strings():
    assert agent._int_arg({"top_k": "3"}, "top_k", 5, 1, 8) == 3
    assert agent._int_arg({"top_k": 7.0}, "top_k", 5, 1, 8) == 7
    assert agent._int_arg({"top_k": 99}, "top_k", 5, 1, 8) == 8
    assert agent._int_arg({"top_k": -4}, "top_k", 5, 1, 8) == 1
    assert agent._int_arg({"top_k": float("inf")}, "top_k", 5, 1, 8) == 5
    assert agent._int_arg({"top_k": float("nan")}, "top_k", 5, 1, 8) == 5


def test_bad_section_limit_does_not_crash(monkeypatch):
    seen = {}
    monkeypatch.setattr(agent, "get_section", lambda q, limit: seen.setdefault("limit", limit) and [])
    payload, trace = agent._safe_run_tool("get_section", {"section_query": "7.11", "limit": "lots"},
                                          agent.EvidencePool())
    assert seen["limit"] == 12
    assert "error" in payload and "error" not in trace   # "no section matched", not a crash


def test_tool_exception_becomes_error_payload(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("No structured chunks found")
    monkeypatch.setattr(agent, "search", boom)
    payload, trace = agent._safe_run_tool("search_spec", {"query": "x"}, agent.EvidencePool())
    assert "No structured chunks found" in payload["error"]
    assert trace["found"] == 0 and "RuntimeError" in trace["error"]
    assert "ERROR" in agent.format_trace_line({**trace, "step": 1})


def test_non_mapping_tool_arguments_become_safe_trace_payload():
    payload, trace = agent._safe_run_tool("get_section", ["not", "a", "mapping"], agent.EvidencePool())
    assert "error" in payload
    assert trace["args"] == {"raw": ["not", "a", "mapping"]}
