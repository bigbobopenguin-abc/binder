"""Offline regression tests for document evidence and the streamed API."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app
from binder import retrieval
from binder.evidence import check_answer, search_turn, select_figures
from scripts.eval_evidence import evaluate

client = TestClient(app.app)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(app.llm, "configured", lambda: False)
    monkeypatch.setattr(app.llm, "embeddings_configured", lambda: False)
    monkeypatch.setattr(app, "ACCESS_CODE", "")


def ask(question, **kwargs):
    r = client.post("/api/ask", json={"question":question, **kwargs})
    assert r.status_code == 200
    return [json.loads(line) for line in r.text.splitlines()]


@pytest.mark.parametrize("source,question,location,page", [
    ("MK4_Maintenance_Extract.xlsx", "Check the fans", "A6:E6", 2),
    ("MK4_Quick_Guide_Derived.docx", "Satin sheet", "Satin sheet", 1),
    ("MK4_Handbook_1.02.pdf", "load filament", "p. 22", 22),
])
def test_source_filter_and_pages(source, question, location, page):
    events = ask(question, source=source)
    evidence = events[0]["evidence"]
    assert all(e["file"] == source for e in evidence)
    e = next(e for e in evidence if location in e["where"])
    assert e["boxes"] and e["page"] == page
    assert client.get(e["page_image"]).headers["content-type"] == "image/jpeg"
    if not source.endswith(".pdf"):
        assert "reference p." in e["where"]


def test_unknown_document_and_empty_results():
    assert client.post("/api/ask", json={"question":"load", "source":"other.pdf"}).status_code == 422
    events = ask("zzzzxxxxxyyyy")
    assert "[NOT_FOUND]" in events[1]["text"] and not events[-1]["cited"]


def test_scope_retained_when_searching_with_context():
    def search(q, k, mode, source):
        assert source == "selected"
        return [{"id": q+str(i)} for i in range(k)]
    hits = search_turn(SimpleNamespace(search=search), "satin", "how to clean", 4, "bm25", "selected")
    assert [p["id"] for p in hits] == ["satin0","how to clean satin0","satin1","how to clean satin1"]


@pytest.mark.parametrize("draft", [
    "Unsupported answer", "Unsupported answer [E0]", "Unsupported answer [E1] [E99]",
    "[CONFLICT] Unsupported answer [E1]", "Unsupported answer [E0001]",
])
def test_bad_draft_never_streams(monkeypatch, draft):
    monkeypatch.setattr(app.llm, "configured", lambda: True)
    monkeypatch.setattr(app.llm, "stream_answer", lambda *args: iter([draft[:5],draft[5:]]))
    events = ask("How do I load filament?")
    assert "Unsupported answer" not in json.dumps(events)
    assert events[1]["type"] == "error" and events[-1]["cited"]


def test_model_failure_never_leaks_partial_reply(monkeypatch):
    def fail(*args):
        yield "Partial claim"
        raise RuntimeError("timeout")
    monkeypatch.setattr(app.llm, "configured", lambda: True)
    monkeypatch.setattr(app.llm, "stream_answer", fail)
    events = ask("load filament")
    assert "Partial claim" not in json.dumps(events)
    assert events[-1]["type"] == "done" and events[-1]["cited"]


def test_conflict_and_clarification():
    hits = [{"file":"a"},{"file":"b"}]
    assert not check_answer("[CONFLICT] A [E1] B [E2]", hits)[2]
    assert not check_answer("[CLARIFY] Which one?", hits)[2]
    assert check_answer("[CONFLICT] A [E1] B [E2]", [hits[0]]*2)[2]


def test_loading_question_finds_illustrated_page_from_chat():
    events = ask("How do I load filament?")
    assert events[-1]["figures"][0]["id"] == "MK4_Handbook_1.02-p23-f4"


def test_figure_boundaries_and_duplicate_citations():
    ix = retrieval.get_index()
    page = ix.by_id["MK4_Handbook_1.02-p17-0"]
    found = select_figures(ix, [page,page], [1,2], "Bed preheat error", "")
    assert [f["id"] for f in found] == ["MK4_Handbook_1.02-p17-f2"]
    assert not select_figures(ix, [page], [], "Bed preheat error", "")
    assert not select_figures(ix, [page], [1], "Nozzle diameter", "")


def test_all_assets_and_cache_alignment():
    ix = retrieval.get_index()
    for p in ix.passages:
        e = app.public_passage(p, 1)
        assert e["page"] and e["boxes"] and (ROOT/"public"/e["page_image"].lstrip("/")).is_file()
    for f in ix.figures:
        assert (ROOT/"public"/f["src"].lstrip("/")).is_file()
    cache = json.loads(retrieval.EMBED_PATH.read_text(encoding="utf-8"))
    assert cache["fingerprint"] == ix.fingerprint
    assert len(cache["vectors"]) == len(ix.passages)


def test_stale_cache_does_not_match_reordered_passages():
    ix = retrieval.get_index()
    changed = retrieval.Index({"passages":ix.passages[::-1],"figures":[]})
    assert changed.fingerprint != ix.fingerprint
    assert not changed.load_vectors()


def test_evidence_benchmark_reproduces_saved_results():
    cases = json.loads((ROOT/"tests/evidence_cases.json").read_text(encoding="utf-8"))
    results = evaluate(retrieval.get_index(), cases)
    assert results == json.loads((ROOT/"data/evidence_eval.json").read_text(encoding="utf-8"))
    assert results["scoped"]["top5"] == results["scoped"]["n"]
    assert results["figures"]["top1"] > results["figures"]["previous_top1"]
