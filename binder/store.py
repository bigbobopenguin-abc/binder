"""Saved users (profiles) and their conversations.

Supabase is used when SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are set
(see binder/supabase_store.py). Otherwise:

Uses Upstash Redis through its REST API when Vercel's Upstash integration is
connected (it sets KV_REST_API_URL and KV_REST_API_TOKEN). Python talks to it
with the standard library, so no extra package is needed.

Without a database, `available()` is False and the page keeps history in the
browser instead.

Keys:
  binder:profiles               hash  profile id -> profile JSON
  binder:chats:<profile id>     zset  conversation id, scored by last update
  binder:chat:<conversation id> string conversation JSON
"""
from __future__ import annotations

import json
import os
import urllib.request

MAX_CHATS_PER_PROFILE = 50
MAX_PROFILES = 30


def _config() -> tuple[str, str] | None:
    url = os.environ.get("KV_REST_API_URL") or os.environ.get("UPSTASH_REDIS_REST_URL")
    token = os.environ.get("KV_REST_API_TOKEN") or os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    return (url.rstrip("/"), token) if url and token else None


from binder import supabase_store as _sb


def backend() -> str | None:
    if _memory is not None:
        return "memory"
    if _sb.configured():
        return "supabase"
    if _config():
        return "upstash"
    return None


def available() -> bool:
    return backend() is not None


def _use_sb() -> bool:
    return _memory is None and _sb.configured()


# Tests (and local runs without Upstash) can use an in-memory store.
_memory: dict | None = None


def use_memory() -> None:
    global _memory
    _memory = {}


def _cmd(*args):
    """Run one Redis command."""
    if _memory is not None:
        return _memory_cmd(*args)
    url, token = _config()
    req = urllib.request.Request(url, data=json.dumps([str(a) for a in args]).encode(),
                                 headers={"Authorization": f"Bearer {token}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        out = json.loads(resp.read())
    if "error" in out:
        raise RuntimeError(out["error"])
    return out["result"]


def _memory_cmd(op, key=None, *rest):
    m = _memory
    if op == "HSET":
        m.setdefault(key, {})[rest[0]] = rest[1]; return 1
    if op == "HGET":
        return m.get(key, {}).get(rest[0])
    if op == "HDEL":
        return int(m.get(key, {}).pop(rest[0], None) is not None)
    if op == "HVALS":
        return list(m.get(key, {}).values())
    if op == "HLEN":
        return len(m.get(key, {}))
    if op == "SET":
        m[key] = rest[0]; return "OK"
    if op == "GET":
        return m.get(key)
    if op == "DEL":
        return int(m.pop(key, None) is not None)
    if op == "ZADD":
        m.setdefault(key, {})[rest[1]] = float(rest[0]); return 1
    if op == "ZREM":
        return int(m.get(key, {}).pop(rest[0], None) is not None)
    if op == "ZREVRANGE":
        items = sorted(m.get(key, {}).items(), key=lambda kv: -kv[1])
        return [k for k, _ in items[int(rest[0]): int(rest[1]) + 1 if int(rest[1]) >= 0 else None]]
    if op == "ZCARD":
        return len(m.get(key, {}))
    raise ValueError(op)


# ---------- profiles ----------

def list_profiles() -> list[dict]:
    if _use_sb(): return _sb.list_profiles()
    profiles = [json.loads(v) for v in _cmd("HVALS", "binder:profiles") or []]
    return sorted(profiles, key=lambda p: p.get("created", 0))


def get_profile(pid: str) -> dict | None:
    if _use_sb(): return _sb.get_profile(pid)
    raw = _cmd("HGET", "binder:profiles", pid)
    return json.loads(raw) if raw else None


def save_profile(profile: dict) -> dict:
    if _use_sb(): return _sb.save_profile(profile)
    if not get_profile(profile["id"]) and (_cmd("HLEN", "binder:profiles") or 0) >= MAX_PROFILES:
        raise ValueError("Too many users. Delete one first.")
    _cmd("HSET", "binder:profiles", profile["id"], json.dumps(profile))
    return profile


def delete_profile(pid: str) -> None:
    if _use_sb(): return _sb.delete_profile(pid)
    for cid in _cmd("ZREVRANGE", f"binder:chats:{pid}", 0, -1) or []:
        _cmd("DEL", f"binder:chat:{cid}")
    _cmd("DEL", f"binder:chats:{pid}")
    _cmd("HDEL", "binder:profiles", pid)


# ---------- conversations ----------

def list_chats(pid: str) -> list[dict]:
    if _use_sb(): return _sb.list_chats(pid)
    out = []
    for cid in _cmd("ZREVRANGE", f"binder:chats:{pid}", 0, MAX_CHATS_PER_PROFILE - 1) or []:
        raw = _cmd("GET", f"binder:chat:{cid}")
        if raw:
            c = json.loads(raw)
            out.append({"id": c["id"], "title": c["title"], "updated": c["updated"],
                        "questions": [t["q"] for t in c["turns"]]})
    return out


def get_chat(cid: str) -> dict | None:
    if _use_sb(): return _sb.get_chat(cid)
    raw = _cmd("GET", f"binder:chat:{cid}")
    return json.loads(raw) if raw else None


def save_chat(chat: dict) -> None:
    if _use_sb(): return _sb.save_chat(chat)
    key = f"binder:chats:{chat['profile']}"
    _cmd("SET", f"binder:chat:{chat['id']}", json.dumps(chat))
    _cmd("ZADD", key, chat["updated"], chat["id"])
    # Keep the newest conversations only.
    extra = _cmd("ZREVRANGE", key, MAX_CHATS_PER_PROFILE, -1) or []
    for old in extra:
        _cmd("ZREM", key, old)
        _cmd("DEL", f"binder:chat:{old}")


def delete_chat(pid: str, cid: str) -> None:
    if _use_sb(): return _sb.delete_chat(pid, cid)
    _cmd("ZREM", f"binder:chats:{pid}", cid)
    _cmd("DEL", f"binder:chat:{cid}")
