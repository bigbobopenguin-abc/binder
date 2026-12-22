"""Binder web app: a FastAPI server that Vercel runs as one function.

  GET  /            the chat page (public/index.html)
  GET  /api/status  whether the AI answer step is configured
  POST /api/ask     search the documents, then stream an answer

Run locally:  uvicorn app:app --reload
"""
from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from binder import llm
from binder.retrieval import active_mode, evaluated_mode, get_index

ROOT = Path(__file__).resolve().parent
ACCESS_CODE = os.environ.get("BINDER_ACCESS_CODE", "")   # optional shared password
TOP_K = 8
MAX_FIGURES = 3

app = FastAPI(title="Binder")


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=12)


def check_code(code: str | None) -> None:
    if ACCESS_CODE and not secrets.compare_digest(code or "", ACCESS_CODE):
        raise HTTPException(status_code=401, detail="Access code needed")


def public_passage(p: dict, n: int) -> dict:
    return {
        "id": f"E{n}", "file": p["file"], "where": p["where"], "page": p["page"],
        "authority": p["authority"], "url": p["url"], "text": p["text"],
        "boxes": p.get("boxes", []),
        "found_by": p.get("found_by", {}),
        "page_image": f"/pages/{Path(p['file']).stem}-p{p['page']}.jpg" if p["page"] else None,
    }


def extractive(passages: list[dict]) -> str:
    """Answer used when no model is configured: the best passages, quoted."""
    if not passages:
        return "[NOT_FOUND] I couldn't find this in the documents."
    out = ["The AI answer step is off, so here are the most relevant passages:\n"]
    for i, p in enumerate(passages[:3], 1):
        snippet = re.sub(r"\s+", " ", p["text"])[:280]
        out.append(f"- {snippet}… [E{i}]")
    return "\n".join(out)


@app.get("/api/status")
def status():
    ix = get_index()
    return {
        "llm": llm.configured(),
        "provider": llm.PROVIDER if llm.configured() else None,
        "model": llm.MODEL if llm.configured() else None,
        "retrieval": active_mode(),
        "retrieval_evaluated": evaluated_mode(),
        "needs_code": bool(ACCESS_CODE),
        "passages": len(ix.passages),
        "figures": len(ix.figures),
    }


@app.post("/api/ask")
def ask(body: Ask, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code)
    ix = get_index()
    history = [t.model_dump() for t in body.history][-6:]

    # Follow-ups like "what about the satin one?" need the earlier question too.
    prev = next((t["content"] for t in reversed(history) if t["role"] == "user"), "")
    mode = active_mode()
    hits = ix.search(body.question, TOP_K, mode=mode)
    if prev and len(body.question.split()) < 8:
        seen = {h["id"] for h in hits}
        hits += [h for h in ix.search(f"{prev} {body.question}", TOP_K, mode=mode) if h["id"] not in seen]
        hits = hits[:TOP_K]

    evidence = [public_passage(p, n) for n, p in enumerate(hits, 1)]
    if hits:
        mode = hits[0]["mode"]   # what actually ran (hybrid falls back to bm25 if embeddings fail)

    def events():
        yield json.dumps({"type": "evidence", "evidence": evidence, "retrieval": mode}) + "\n"
        text = ""
        try:
            if llm.configured() and hits:
                for chunk in llm.stream_answer(body.question, history, hits):
                    text += chunk
                    yield json.dumps({"type": "delta", "text": chunk}) + "\n"
            else:
                text = extractive(hits)
                yield json.dumps({"type": "delta", "text": text}) + "\n"
        except Exception as exc:  # API down, rate limit, bad key...
            msg = ("The answer service is unavailable right now "
                   f"({type(exc).__name__}). The matching passages are listed below.")
            yield json.dumps({"type": "error", "message": msg}) + "\n"

        # Check every citation against the passages that were actually retrieved.
        cited = sorted({int(n) for n in re.findall(r"\[E(\d+)\]", text)})
        valid = [n for n in cited if 1 <= n <= len(hits)]
        figures, seen_pages = [], set()
        for n in valid:
            p = hits[n - 1]
            key = (p["file"], p["page"])
            if key in seen_pages:
                continue
            seen_pages.add(key)
            for f in ix.figures_for(p):
                figures.append({**f, "evidence": f"E{n}"})
        yield json.dumps({
            "type": "done",
            "cited": [f"E{n}" for n in valid],
            "invalid": [f"E{n}" for n in cited if n not in valid],
            "figures": figures[:MAX_FIGURES],
        }) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


# Local development: serve the page and images. On Vercel, files in public/
# are served by the CDN before requests reach this app.
# (Vercel does not copy public/ into the function, so only mount it if present.)
if (ROOT / "public").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="public")
