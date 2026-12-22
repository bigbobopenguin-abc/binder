"""Keyword search (BM25) over the passages in data/index.json.

Pure Python with no extra packages, so the Vercel function stays small and
starts fast. The index is loaded once per server instance.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "index.json"

STOP = set("""a an and are as at be by can do does for from how i if in into is it
its me my of on or should so than that the their then there these this to was
what when where which who why will with you your""".split())

# A few words people use for the same thing in this manual.
SYNONYMS = {
    "bed": ["sheet", "heatbed"],
    "plate": ["sheet"],
    "build": ["print"],
    "usb": ["flash", "drive"],
    "sd": ["usb", "drive", "storage"],
    "clog": ["clogged", "jam"],
    "clogged": ["clog", "jam"],
    "ipa": ["isopropyl", "alcohol"],
    "clean": ["cleaning", "isopropyl", "alcohol", "degreasing", "wipe"],
    "wash": ["cleaning", "water", "soap"],
    "isopropyl": ["ipa"],
    "nozzle": ["hotend"],
    "filament": ["material"],
    "calibrate": ["calibration", "selftest", "wizard"],
    "calibration": ["calibrate", "selftest", "wizard"],
}


def stem(word: str) -> str:
    """Very small stemmer: change/changes/changing/changed -> chang."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [stem(w) for w in words if w not in STOP and len(w) > 1]


SYNONYM_WEIGHT = 0.35   # a synonym counts for less than the word the user typed


def query_tokens(text: str) -> dict[str, float]:
    """Query terms with weights: 1 for the user's own words, less for synonyms."""
    out: dict[str, float] = {}
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        out[stem(w)] = 1.0
        for syn in SYNONYMS.get(w, []):
            out.setdefault(stem(syn), SYNONYM_WEIGHT)
    return out


class Index:
    def __init__(self, data: dict, k1: float = 1.4, b: float = 0.75):
        self.passages = data["passages"]
        self.figures = data["figures"]
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(p["text"])) for p in self.passages]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.figs_by_page: dict[tuple[str, int], list[dict]] = {}
        for f in self.figures:
            self.figs_by_page.setdefault((f["file"], f["page"]), []).append(f)

    def score(self, q: dict[str, float], i: int) -> float:
        d, length, s = self.docs[i], self.lens[i], 0.0
        for t, weight in q.items():
            tf = d.get(t)
            if tf:
                s += weight * self.idf[t] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / self.avg))
        return s

    def search(self, question: str, k: int = 6) -> list[dict]:
        q = query_tokens(question)
        if not q:
            return []
        scored = sorted(((self.score(q, i), i) for i in range(len(self.docs))), reverse=True)
        hits = []
        for s, i in scored[:k]:
            if s <= 0:
                break
            hits.append({**self.passages[i], "score": round(s, 3)})
        return hits

    def figures_for(self, passage: dict) -> list[dict]:
        if passage.get("page") is None:
            return []
        return self.figs_by_page.get((passage["file"], passage["page"]), [])


@lru_cache(maxsize=1)
def get_index() -> Index:
    return Index(json.loads(INDEX_PATH.read_text()))
