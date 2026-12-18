"""Offline tests for the pure parts of retrieve.py (no models, no Qdrant)."""
from retrieve import Hit, dedupe, rrf_fuse, tokenize


def test_tokenize_keeps_identifiers_and_parts():
    toks = tokenize("What does CanIf_RxIndication do?")
    assert "canif_rxindication" in toks
    assert "rxindication" in toks and "canif" in toks
    assert "what" not in toks and "does" not in toks   # stopwords


def test_dedupe_by_normalised_text():
    hits = [Hit("a", {"text": "same  text"}, 1), Hit("b", {"text": "same text"}, 1),
            Hit("c", {"text": "other"}, 1)]
    assert [h.id for h in dedupe(hits)] == ["a", "c"]


def test_rrf_prefers_chunks_found_by_both():
    dense = [Hit("x", {"text": "x"}, 0.9), Hit("y", {"text": "y"}, 0.8)]
    bm25 = [Hit("z", {"text": "z"}, 12.0), Hit("y", {"text": "y"}, 11.0)]
    fused = rrf_fuse([dense, bm25])
    assert fused[0].id == "y"
    assert {h.id for h in fused} == {"x", "y", "z"}
