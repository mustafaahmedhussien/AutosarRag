"""Sanity checks on the committed test sets and result files."""
import glob
import json
import os
import re

import pytest

from evaluate import load_testset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REQ_ID = re.compile(r"^(?:SWS|SRS|RS|ECUC)_[A-Za-z0-9]+(?:_[A-Za-z]+)?_\d{5}$")


def test_qa_testset():
    rows = load_testset(os.path.join(ROOT, "validation", "testset_CANif.jsonl"))
    assert rows, "testset is empty"
    questions = [r["q"] for r in rows]
    assert len(questions) == len(set(questions)), "duplicate questions"
    for r in rows:
        assert r["q"].strip()
        assert isinstance(r["ids"], list)
        assert all(REQ_ID.match(i) for i in r["ids"]), r
    assert any(not r["ids"] for r in rows), "no negative questions left"


@pytest.mark.parametrize("name", ["testset_CANInterface.jsonl", "not_applicable_CANInterface.jsonl"])
def test_traceability_sets(name):
    rows = load_testset(os.path.join(ROOT, "traceability", name))
    assert rows
    ids = [r["srs_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate srs_id"
    for r in rows:
        assert REQ_ID.match(r["srs_id"]), r["srs_id"]
        assert all(REQ_ID.match(i) for i in r["relevant"]), r["srs_id"]


def _committed_json_files():
    """Every .json in the repo, skipping virtualenvs and hidden folders (.venv, .git, ...)."""
    skip = {"venv", "node_modules", "__pycache__"}
    for path in glob.glob(os.path.join(ROOT, "**", "*.json"), recursive=True):
        parts = os.path.relpath(path, ROOT).split(os.sep)[:-1]
        if not any(p.startswith(".") or p in skip for p in parts):
            yield path


@pytest.mark.parametrize("path", sorted(_committed_json_files()))
def test_json_files_parse(path):
    with open(path, encoding="utf-8") as f:
        json.load(f)
