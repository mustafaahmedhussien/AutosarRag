"""Offline tests for evaluate.py scoring helpers."""
from evaluate import all_expected_retrieved, rank_of_first_hit
from retrieve import Hit


def _hits(*ids):
    return [Hit(str(i), {"req_id": rid, "text": f"see [{rid}]"}, 1.0) for i, rid in enumerate(ids)]


def test_rank_matches_req_id_case_insensitively():
    hits = _hits(None, "SWS_CANIF_00001", "SWS_CANIF_00002")
    assert rank_of_first_hit(hits, ["sws_canif_00002"]) == 3
    assert rank_of_first_hit(hits, ["SWS_CANIF_09999"]) is None


def test_all_expected_retrieved():
    hits = _hits("SWS_CANIF_00001", "SWS_CANIF_00002")
    assert all_expected_retrieved(hits, ["SWS_CANIF_00001", "SWS_CANIF_00002"])
    assert not all_expected_retrieved(hits, ["SWS_CANIF_00001", "SWS_CANIF_00003"])
