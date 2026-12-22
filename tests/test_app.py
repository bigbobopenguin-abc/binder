"""Run with:  pytest -q"""
import json

from fastapi.testclient import TestClient

import app as binder_app
from binder.retrieval import get_index

client = TestClient(binder_app.app)


def lines(resp):
    return [json.loads(l) for l in resp.text.splitlines() if l.strip()]


def test_retrieval_finds_expected_pages():
    ix = get_index()
    cases = {
        "How do I clean the textured print sheet?": ("MK4_Handbook_1.02.pdf", 58),
        "How do I load filament?": ("MK4_Handbook_1.02.pdf", 22),
        "Can I print from an SD card?": ("PrusaMK4_SOP.pdf", 2),
        "How do I change the nozzle?": ("MK4_Handbook_1.02.pdf", 12),
    }
    for q, (file, page) in cases.items():
        top5 = [(h["file"], h["page"]) for h in ix.search(q, 5)]
        assert (file, page) in top5, (q, top5)


def test_all_file_types_indexed():
    files = {p["file"] for p in get_index().passages}
    assert {".pdf", ".docx", ".xlsx"} <= {f[f.rfind("."):] for f in files}


def test_pdf_passages_have_highlight_boxes():
    for p in get_index().passages:
        if p["page"]:
            assert p["boxes"], p["id"]
            for x0, y0, x1, y1 in p["boxes"]:
                assert 0 <= x0 < x1 <= 1.001 and 0 <= y0 < y1 <= 1.001


def test_ask_without_model_returns_passages(monkeypatch):
    monkeypatch.setattr(binder_app.llm, "configured", lambda: False)
    ev = lines(client.post("/api/ask", json={"question": "How do I load filament?"}))
    assert ev[0]["type"] == "evidence" and ev[0]["evidence"]
    assert ev[-1]["type"] == "done" and ev[-1]["cited"]


def test_fake_citations_are_dropped(monkeypatch):
    monkeypatch.setattr(binder_app.llm, "configured", lambda: True)
    monkeypatch.setattr(binder_app.llm, "stream_answer",
                        lambda q, h, p: iter(["Use IPA [E1] and acetone [E99]."]))
    done = lines(client.post("/api/ask", json={"question": "clean textured sheet"}))[-1]
    assert done["cited"] == ["E1"] and done["invalid"] == ["E99"]


def test_access_code(monkeypatch):
    monkeypatch.setattr(binder_app, "ACCESS_CODE", "team67")
    assert client.post("/api/ask", json={"question": "load filament"}).status_code == 401
    ok = client.post("/api/ask", json={"question": "load filament"}, headers={"x-access-code": "team67"})
    assert ok.status_code == 200


def test_prompt_contains_evidence_and_question():
    hits = get_index().search("load filament", 2)
    msgs = binder_app.llm.build_messages("How?", [], hits)
    assert "[E1]" in msgs[-1]["content"] and "QUESTION: How?" in msgs[-1]["content"]
