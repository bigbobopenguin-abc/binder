"""Saved users and conversations in Supabase (Postgres), through its REST API.

Needs SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (Vercel's Supabase integration
sets both). The service-role key stays on the server; the tables have row level
security switched on with no policies, so the public anon key cannot read them.
Create the tables once with supabase/schema.sql.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.error
import urllib.request

MAX_CHATS_PER_PROFILE = 50
MAX_PROFILES = 30


def configured() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and _key())


def _key() -> str:
    return os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_SECRET_KEY") or ""


def _request(method: str, table: str, query: dict | None = None, body=None, prefer: str = ""):
    url = f"{os.environ['SUPABASE_URL'].rstrip('/')}/rest/v1/{table}"
    if query:
        url += "?" + urllib.parse.urlencode(query, safe=",.()*")
    headers = {"apikey": _key(), "Content-Type": "application/json"}
    if _key().startswith("eyJ"):
        # legacy service_role key (a JWT). New sb_secret_ keys go in apikey only.
        headers["Authorization"] = f"Bearer {_key()}"
    if prefer:
        headers["Prefer"] = prefer
    req = urllib.request.Request(url, method=method, headers=headers,
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            info = json.loads(exc.read())
            msg = info.get("message") or info.get("msg") or info.get("error") or ""
            code = info.get("code") or ""
        except Exception:
            msg, code = "", ""
        raise StoreError(f"Supabase {exc.code} {code}: {msg}".strip()) from None
    return json.loads(raw) if raw else None


class StoreError(RuntimeError):
    pass


def _eq(v: str) -> str:
    return "eq." + v


# ---------- profiles ----------

def list_profiles() -> list[dict]:
    return _request("GET", "binder_profiles", {"select": "id,name,role,color,created", "order": "created.asc"}) or []


def get_profile(pid: str) -> dict | None:
    rows = _request("GET", "binder_profiles", {"select": "id,name,role,color,created", "id": _eq(pid)}) or []
    return rows[0] if rows else None


def save_profile(profile: dict) -> dict:
    if not get_profile(profile["id"]) and len(list_profiles()) >= MAX_PROFILES:
        raise ValueError("Too many users. Delete one first.")
    _request("POST", "binder_profiles", body=profile, prefer="resolution=merge-duplicates,return=minimal")
    return profile


def delete_profile(pid: str) -> None:
    # binder_chats.profile references binder_profiles with ON DELETE CASCADE
    _request("DELETE", "binder_profiles", {"id": _eq(pid)})


# ---------- conversations ----------

def list_chats(pid: str) -> list[dict]:
    return _request("GET", "binder_chats", {"select": "id,title,updated,questions", "profile": _eq(pid),
                                            "order": "updated.desc", "limit": str(MAX_CHATS_PER_PROFILE)}) or []


def get_chat(cid: str) -> dict | None:
    rows = _request("GET", "binder_chats", {"select": "id,profile,title,turns,updated", "id": _eq(cid)}) or []
    return rows[0] if rows else None


def save_chat(chat: dict) -> None:
    row = {**chat, "questions": [t["q"] for t in chat["turns"]]}
    _request("POST", "binder_chats", body=row, prefer="resolution=merge-duplicates,return=minimal")
    # Keep the newest conversations only.
    old = _request("GET", "binder_chats", {"select": "id", "profile": _eq(chat["profile"]), "order": "updated.desc",
                                           "offset": str(MAX_CHATS_PER_PROFILE)}) or []
    if old:
        _request("DELETE", "binder_chats", {"id": "in.(" + ",".join(r["id"] for r in old) + ")"})


def delete_chat(pid: str, cid: str) -> None:
    _request("DELETE", "binder_chats", {"id": _eq(cid), "profile": _eq(pid)})
