"""Offline tests for answer.py: quote checks, citation keys and output verification."""
import answer
import retrieve
from retrieve import Hit

REQ_A = {"kind": "requirement", "req_id": "SWS_CANIF_00864", "section": "7.20 Channel modes",
         "text": "After initialization the PDU channel mode of all channels shall be CANIF_ONLINE."}
REQ_B = {"kind": "requirement", "req_id": "SWS_CANIF_00866", "section": "7.20 Channel modes",
         "text": "On bus-off CanIf shall set the PDU channel mode of the channel to CANIF_TX_OFFLINE."}
PROSE = {"kind": "prose", "section": "7.20 Channel modes", "page": 50,
         "text": "This chapter describes the PDU channel modes of CanIf."}


def test_source_key():
    assert answer.source_key(REQ_A) == "SWS_CANIF_00864"
    assert answer.source_key(PROSE) == "SECTION 7.20"
    assert answer.source_key({"page": 48}) == "PAGE 48"


def test_quote_matching():
    text = REQ_A["text"]
    assert answer.quote_exact("the PDU channel mode of all channels", text)
    assert answer.quote_in("PDU channel mode of ALL channels, shall be", text)
    assert not answer.quote_in("too short", text)                       # under MIN_QUOTE_WORDS
    assert not answer.quote_in("the transmit buffers shall be cleared", text)


def test_verify_output(monkeypatch):
    monkeypatch.setattr(retrieve, "all_chunks", lambda: [REQ_A, REQ_B])
    hits = [Hit("1", PROSE, 1.0), Hit("2", REQ_A, 0.9)]

    # Not supported -> refusal.
    assert answer.verify_output({"supported": False, "claims": []}, hits)["refused"]

    out = {"supported": True, "claims": [
        # Good claim, cites the right excerpt.
        {"text": "Channels start online.", "citations": [2],
         "quote": "PDU channel mode of all channels shall be CANIF_ONLINE"},
        # Invalid excerpt number -> dropped.
        {"text": "Bogus.", "citations": [9], "quote": "PDU channel mode of all channels"},
        # Quote not in the cited excerpt -> dropped.
        {"text": "Wrong quote.", "citations": [2], "quote": "transmit buffers shall be cleared now"},
    ]}
    res = answer.verify_output(out, hits)
    assert not res["refused"]
    assert [c["citations"] for c in res["claims"]] == [["SWS_CANIF_00864"]]
    assert res["invalid_citations"] == [9]
    assert res["quote_failures"] == 1


def test_snap_citation(monkeypatch):
    monkeypatch.setattr(retrieve, "all_chunks", lambda: [REQ_A, REQ_B, PROSE])
    # Quote from REQ_B while the model cited the prose chunk -> snapped to REQ_B.
    assert answer.snap_citation("set the PDU channel mode of the channel to CANIF_TX_OFFLINE",
                                PROSE) == ["SWS_CANIF_00866"]
    # Quote found nowhere -> no snapping.
    assert answer.snap_citation("this sentence is not in any requirement", PROSE) == []
