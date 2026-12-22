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

import time
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Path as PathParam
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from binder import llm, store
from binder.evidence import check_answer, search_turn, select_figures
from binder.retrieval import active_mode, evaluated_mode, get_index

ROOT = Path(__file__).resolve().parent
ACCESS_CODE = os.environ.get("BINDER_ACCESS_CODE", "")   # optional shared password
TOP_K = 8
MAX_FIGURES = 3

app = FastAPI(title="Binder")


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


ROLES = ("Technician", "Operator", "Student", "Supervisor")
ID = r"^[A-Za-z0-9_-]{6,40}$"
PathId = Annotated[str, PathParam(pattern=ID)]


PHOTO = r"^data:image/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$"
MAX_PHOTOS = 3


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    source: str | None = Field(default=None, max_length=200)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    role: Literal[ROLES] | None = None
    name: str | None = Field(default=None, max_length=40)
    # Photos of the printer or print, resized in the browser (about 300 KB each).
    images: list[Annotated[str, Field(max_length=1_400_000, pattern=PHOTO)]] = Field(
        default_factory=list, max_length=MAX_PHOTOS)


def check_code(code: str | None) -> None:
    if ACCESS_CODE and not secrets.compare_digest(code or "", ACCESS_CODE):
        raise HTTPException(status_code=401, detail="Access code needed")


def public_passage(p: dict, n: int) -> dict:
    page = p["page"] or p.get("reference_page")
    where = p["where"] if p["page"] or not page else f"reference p. {page}, {p['where']}"
    return {
        "reference_page": p.get("reference_page"),
        "id": f"E{n}", "file": p["file"], "where": where, "page": page,
        "authority": p["authority"], "url": p["url"], "text": p["text"],
        "pid": p["id"],
        "boxes": p.get("boxes", []),
        "found_by": p.get("found_by", {}),
        "page_image": f"/pages/{Path(p['file']).stem}-p{page}.jpg" if page else None,
    }


def extractive(passages: list[dict], ids: list[int] | None = None) -> str:
    """Answer used when no model is configured: the best passages, quoted."""
    if not passages:
        return "[NOT_FOUND] I couldn't find this in the documents."
    out = ["Matching source excerpts · open a citation for the complete passage.\n"]
    for i in ids or range(1, min(3, len(passages))+1):
        p = passages[i-1]
        excerpt = p["text"].split("\nSource URL:")[0]
        if excerpt.startswith("Source: Prusa Knowledge Base"):
            excerpt = excerpt.partition("\n")[2]
        excerpt = re.sub(r"\s+", " ", excerpt)
        snippet = excerpt[:280]
        dots = "…" if len(excerpt) > 280 else ""
        out.append(f"- {snippet}{dots} [E{i}]")
    return "\n".join(out)


# ---------- fixed safety notes (added by code, not by the model) ----------

EMERGENCY = re.compile(r"emergenc|911|\b(fire|smoke|injur\w*|hurt|burn\w*|bleed\w*|ambulance|police|"
                       r"accident|first aid|evacuat\w*|ehs|unconscious|shock)\b", re.I)
SG_EMERGENCY_NOTE = (
    "The site SOP was written for Penn State Abington in the USA, so its emergency numbers "
    "(911 and the campus EHS line) are for that campus. In Singapore, call 995 for fire or an "
    "ambulance and 999 for the police, then follow your own workshop's emergency procedure. "
    "(General Singapore information, not from Binder's documents.)")


def safety_notes(question: str, answer: str, used: list[dict]) -> list[str]:
    """Always add the Singapore note when an emergency answer leans on the US site SOP."""
    uses_sop = any(p["file"] == "PrusaMK4_SOP.pdf" for p in used)
    if uses_sop and (EMERGENCY.search(question) or EMERGENCY.search(answer)):
        return [SG_EMERGENCY_NOTE]
    return []


# ---------- sign-in, users and saved conversations ----------

class Login(BaseModel):
    code: str = Field(default="", max_length=200)


@app.post("/api/login")
def login(body: Login):
    check_code(body.code)
    return {"ok": True}


class Profile(BaseModel):
    id: str = Field(pattern=ID)
    name: str = Field(min_length=1, max_length=40)
    role: Literal[ROLES]
    color: str = Field(default="#F2C01D", pattern=r"^#[0-9A-Fa-f]{6}$")


class SavedEvidence(BaseModel):
    pid: str = Field(max_length=120)
    found_by: dict[str, int] = Field(default_factory=dict)


class SavedTurn(BaseModel):
    q: str = Field(max_length=500)
    text: str = Field(max_length=8000)
    mode: str = Field(default="", max_length=20)
    cited: list[str] = Field(default_factory=list, max_length=20)
    error: str = Field(default="", max_length=300)
    notes: list[str] = Field(default_factory=list, max_length=3)
    photos: int = Field(default=0, ge=0, le=3)
    seen: str = Field(default="", max_length=600)
    ev: list[SavedEvidence] = Field(default_factory=list, max_length=12)
    figures: list[dict] = Field(default_factory=list, max_length=MAX_FIGURES)


class Chat(BaseModel):
    profile: str = Field(pattern=ID)
    title: str = Field(max_length=200)
    turns: list[SavedTurn] = Field(max_length=40)


@app.exception_handler(store._sb.StoreError)
def store_error(request, exc):
    # Shows Supabase's own message (for example a missing table); never the key.
    print("database error:", exc)
    return JSONResponse(status_code=502, content={"detail": f"Database error: {exc}"})


def need_store() -> None:
    if not store.available():
        raise HTTPException(status_code=503, detail="No database connected")


@app.get("/api/profiles")
def profiles(x_access_code: str | None = Header(default=None)):
    check_code(x_access_code); need_store()
    return store.list_profiles()


@app.post("/api/profiles")
def save_profile(body: Profile, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code); need_store()
    old = store.get_profile(body.id) or {}
    try:
        return store.save_profile({**body.model_dump(), "created": old.get("created", int(time.time()))})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/profiles/{pid}")
def delete_profile(pid: PathId, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code); need_store()
    store.delete_profile(pid)
    return {"ok": True}


@app.get("/api/profiles/{pid}/chats")
def chats(pid: PathId, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code); need_store()
    return store.list_chats(pid)


@app.get("/api/chats/{cid}")
def get_chat(cid: PathId, x_access_code: str | None = Header(default=None)):
    """A saved conversation, with each turn's sources looked up again from the index."""
    check_code(x_access_code); need_store()
    chat = store.get_chat(cid)
    if not chat:
        raise HTTPException(status_code=404, detail="Not found")
    by_id = get_index().by_id
    for t in chat["turns"]:
        t["evidence"] = [public_passage({**by_id[e["pid"]], "found_by": e["found_by"]}, n)
                         for n, e in enumerate(t.pop("ev"), 1) if e["pid"] in by_id]
    return chat


@app.put("/api/chats/{cid}")
def put_chat(cid: PathId, body: Chat, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code); need_store()
    if not body.turns:
        raise HTTPException(status_code=400, detail="Empty conversation")
    old = store.get_chat(cid)
    if old and old["profile"] != body.profile:
        raise HTTPException(status_code=409, detail="Conversation belongs to another user")
    store.save_chat({"id": cid, **body.model_dump(), "updated": int(time.time() * 1000)})
    return {"ok": True}


@app.delete("/api/profiles/{pid}/chats/{cid}")
def delete_chat(pid: PathId, cid: PathId, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code); need_store()
    store.delete_chat(pid, cid)
    return {"ok": True}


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
        "storage": store.available(),
        "storage_backend": store.backend(),
        "passages": len(ix.passages),
        "figures": len(ix.figures),
    }


def team_users() -> list[dict]:
    """Names and roles from the "Who's using Binder?" screen, so Binder can answer
    "who's in my team?". Empty when there is no database or it can't be reached."""
    if not store.available():
        return []
    try:
        return [{"name": p["name"], "role": p["role"]} for p in store.list_profiles()]
    except Exception as exc:
        print("team list unavailable:", type(exc).__name__, exc)
        return []


@app.post("/api/ask")
def ask(body: Ask, x_access_code: str | None = Header(default=None)):
    check_code(x_access_code)
    ix = get_index()
    if body.source and not any(p["file"] == body.source for p in ix.passages):
        raise HTTPException(status_code=422, detail="Unknown document")
    history = [t.model_dump() for t in body.history][-6:]

    # Follow-ups like "what about the satin one?" need the earlier question too.
    prev = next((t["content"] for t in reversed(history) if t["role"] == "user"), "")
    mode = active_mode()

    # With photos: look first, then search the documents with what was seen.
    seen = ""
    if body.images and llm.configured():
        try:
            seen = llm.describe_images(body.question, body.images)
        except Exception as exc:
            print("photo description failed:", type(exc).__name__, exc)
    query = body.question if not seen or seen.startswith("not a printer photo") else f"{body.question} {seen}"
    hits = search_turn(ix, query, prev, TOP_K, mode, body.source)
    evidence = [public_passage(p, n) for n, p in enumerate(hits, 1)]
    if hits:
        mode = hits[0]["mode"]   # what actually ran (hybrid falls back to bm25 if embeddings fail)

    def events():
        yield json.dumps({"type": "evidence", "evidence": evidence, "retrieval": mode, "seen": seen}) + "\n"
        text, invalid, warning = "", [], ""
        valid = []
        if llm.configured() and hits:
            try:
                # Keep an incomplete answer out of the chat and saved history.
                text = "".join(llm.stream_answer(body.question, history, hits, body.role,
                                                 body.images, body.name, team_users()))
                valid, invalid, warning = check_answer(text, hits)
            except Exception as exc:
                print("answer service failed:", type(exc).__name__)
                warning = "The answer service was unavailable."
        if warning or not text:
            if warning:
                yield json.dumps({"type": "error", "message": warning + " Showing source excerpts instead."}) + "\n"
            valid = valid[:3] or [n for n, hit in enumerate(hits[:3], 1)
                                  if hit["mode"] != "bm25" or hit["score"] >= hits[0]["score"] * .30]
            text = extractive(hits, valid)
        yield json.dumps({"type": "delta", "text": text}) + "\n"
        figures = select_figures(ix, hits, valid, query, text, MAX_FIGURES)
        yield json.dumps({
            "type": "done",
            "notes": safety_notes(body.question, text, [hits[n - 1] for n in valid] or hits[:3]),
            "cited": [f"E{n}" for n in valid],
            "invalid": invalid,
            "figures": figures[:MAX_FIGURES],
        }) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


# Local development: serve the page and images. On Vercel, files in public/
# are served by the CDN before requests reach this app.
# (Vercel does not copy public/ into the function, so only mount it if present.)
if (ROOT / "public").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="public")
