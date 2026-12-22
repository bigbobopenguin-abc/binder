"""Search over the passages in data/index.json, in three modes:

  bm25      keyword search (pure Python, no API calls)
  semantic  meaning-based search with embeddings from the Foundry resource
  hybrid    both lists combined with reciprocal rank fusion (RRF)

Which mode Binder uses is chosen by scripts/eval_retrieval.py: it runs the
test questions through all three and writes the winner to
data/retrieval_eval.json. BINDER_RETRIEVAL overrides it. If embeddings are
not available, Binder falls back to bm25.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
INDEX_PATH = DATA / "index.json"
EMBED_PATH = DATA / "embeddings.json"      # written by scripts/eval_retrieval.py
EVAL_PATH = DATA / "retrieval_eval.json"   # the evaluation result and chosen mode
MODES = ("bm25", "semantic", "hybrid")
RRF_K = 60   # standard constant for reciprocal rank fusion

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
        self.vectors: list[list[float]] | None = None
        self.by_id = {p["id"]: p for p in self.passages}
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

    # ---- keyword ----
    def bm25_ranking(self, question: str) -> list[tuple[float, int]]:
        q = query_tokens(question)
        if not q:
            return []
        scored = sorted(((self.score(q, i), i) for i in range(len(self.docs))), reverse=True)
        return [(s, i) for s, i in scored if s > 0]

    # ---- meaning-based ----
    def load_vectors(self) -> bool:
        """Passage vectors: from data/embeddings.json, or made once per instance."""
        if self.vectors is not None:
            return True
        from binder import llm
        if EMBED_PATH.exists():
            data = json.loads(EMBED_PATH.read_text())
            if data.get("model") == llm.AZURE_EMBED_DEPLOYMENT and len(data["vectors"]) == len(self.passages):
                self.vectors = [_unit(v) for v in data["vectors"]]
                return True
        if not llm.embeddings_configured():
            return False
        self.vectors = [_unit(v) for v in llm.embed([embed_text(p) for p in self.passages])]
        return True

    def semantic_ranking(self, question: str) -> list[tuple[float, int]]:
        from binder import llm
        try:
            if not self.load_vectors() or not llm.embeddings_configured():
                return []
            qv = _unit(llm.embed([question])[0])
        except Exception as exc:  # embedding service down: keyword search still answers
            print(f"semantic search unavailable: {type(exc).__name__}: {exc}")
            return []
        scored = [(sum(a * b for a, b in zip(qv, v)), i) for i, v in enumerate(self.vectors)]
        return sorted(scored, reverse=True)

    # ---- both ----
    def ranking(self, question: str, mode: str):
        """Returns (ranked passages, each passage's rank in each list, mode actually used)."""
        bm = self.bm25_ranking(question) if mode != "semantic" else []
        sem = self.semantic_ranking(question) if mode != "bm25" else []
        if mode != "bm25" and not sem:     # embeddings unavailable: keyword search still works
            bm, mode = bm or self.bm25_ranking(question), "bm25"
        ranks: dict[int, dict[str, int]] = {}
        for name, ranked in (("bm25", bm), ("semantic", sem)):
            for r, (_, i) in enumerate(ranked[:50], 1):
                ranks.setdefault(i, {})[name] = r
        if mode == "bm25":
            return bm, ranks, mode
        if mode == "semantic":
            return sem, ranks, mode
        fused = {i: sum(1 / (RRF_K + r) for r in rk.values()) for i, rk in ranks.items()}
        return sorted(((s, i) for i, s in fused.items()), reverse=True), ranks, mode

    def search(self, question: str, k: int = 6, mode: str | None = None) -> list[dict]:
        """Top k passages. Each says which search found it ("found_by") and the mode used."""
        ranked, ranks, used = self.ranking(question, mode or active_mode())
        return [{**self.passages[i], "score": round(s, 4), "found_by": ranks.get(i, {}), "mode": used}
                for s, i in ranked[:k]]

    def figures_for(self, passage: dict) -> list[dict]:
        if passage.get("page") is None:
            return []
        return self.figs_by_page.get((passage["file"], passage["page"]), [])


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def embed_text(p: dict) -> str:
    """What gets embedded for a passage: where it is from, then its text."""
    return f"{p['file']} {p['where']}\n{p['text']}"[:6000]


def evaluated_mode() -> str | None:
    try:
        return json.loads(EVAL_PATH.read_text()).get("chosen")
    except (OSError, ValueError):
        return None


def active_mode() -> str:
    """The mode Binder answers with: env override, else the evaluation's winner."""
    import os
    from binder import llm
    mode = os.environ.get("BINDER_RETRIEVAL") or evaluated_mode() or "hybrid"
    if mode not in MODES:
        mode = "hybrid"
    if mode != "bm25" and not llm.embeddings_configured():
        return "bm25"
    return mode


@lru_cache(maxsize=1)
def get_index() -> Index:
    return Index(json.loads(INDEX_PATH.read_text()))
