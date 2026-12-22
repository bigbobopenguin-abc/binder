"""Compare BM25, semantic and hybrid search on the same test questions.

    python scripts/eval_retrieval.py            # needs AZURE_OPENAI_* for semantic/hybrid
    python scripts/eval_retrieval.py --bm25-only

For each mode it reports Hit@5 (the right page is in the top 5) and MRR (how
high the first right page is: 1 = first, 0.5 = second ...). The best mode is
written to data/retrieval_eval.json, and the app then uses it automatically.
It also saves the passage embeddings to data/embeddings.json so the live app
does not have to embed every passage again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from binder import llm  # noqa: E402
from binder.retrieval import _unit, EMBED_PATH, EVAL_PATH, MODES, embed_text, get_index  # noqa: E402

K = 5


def first_hit_rank(hits: list[dict], expected: list[dict]) -> int | None:
    want = {(e["file"], p) for e in expected for p in e["pages"]}
    for r, h in enumerate(hits, 1):
        if (h["file"], h["page"]) in want:
            return r
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm25-only", action="store_true")
    args = ap.parse_args()

    questions = json.loads((ROOT / "tests" / "retrieval_questions.json").read_text(encoding="utf-8"))["questions"]
    ix = get_index()
    modes = ["bm25"]
    if not args.bm25_only:
        if not llm.embeddings_configured():
            sys.exit("Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT (or use --bm25-only).")
        ix.vectors = None
        t = time.time()
        vectors = llm.embed([embed_text(p) for p in ix.passages])
        if len(vectors) != len(ix.passages) or any(len(v) != llm.EMBED_DIMENSIONS for v in vectors):
            sys.exit("Incomplete or incompatible embeddings. Existing cache retained.")
        cache = {
            "fingerprint": ix.fingerprint,
            "model": llm.AZURE_EMBED_DEPLOYMENT, "dimensions": llm.EMBED_DIMENSIONS,
            "vectors": [[round(x, 5) for x in v] for v in vectors]}
        ix.vectors = [_unit(v) for v in cache["vectors"]]
        print(f"Embedded {len(vectors)} passages in {time.time() - t:.1f}s -> {EMBED_PATH.name}")
        modes = list(MODES)

    results, per_question = {}, []
    for q in questions:
        row = {"question": q["question"], "type": q["type"]}
        for mode in modes:
            hits = ix.search(q["question"], K, mode=mode)
            if mode != "bm25" and (not hits or hits[0]["mode"] != mode):
                sys.exit(f"{mode} unavailable. No benchmark files were replaced.")
            row[mode] = first_hit_rank(hits, q["expected"])
        per_question.append(row)
    for mode in modes:
        ranks = [r[mode] for r in per_question]
        results[mode] = {
            "hit_at_5": round(sum(r is not None for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
        for t in ("direct", "paraphrase"):
            sub = [r[mode] for r in per_question if r["type"] == t]
            if sub:
                results[mode][f"hit_at_5_{t}"] = round(sum(x is not None for x in sub) / len(sub), 3)

    # Highest Hit@5 wins; MRR breaks ties.
    chosen = max(modes, key=lambda m: (results[m]["hit_at_5"], results[m]["mrr"]))
    if len(modes) == 1:
        chosen = None   # nothing was compared, so let the app decide
    if not args.bm25_only:
        tmp = EMBED_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(EMBED_PATH)
    target = EVAL_PATH.with_name("bm25_eval.json") if args.bm25_only else EVAL_PATH
    target.write_text(json.dumps({
        "chosen": chosen, "k": K, "questions": len(questions),
        "embedding_model": llm.AZURE_EMBED_DEPLOYMENT if len(modes) > 1 else None,
        "results": results, "per_question": per_question}, indent=1), encoding="utf-8")

    print(f"\n{'mode':<10}{'Hit@5':>8}{'MRR':>8}{'direct':>9}{'paraphr.':>10}")
    for m in modes:
        r = results[m]
        print(f"{m:<10}{r['hit_at_5']:>8.0%}{r['mrr']:>8.2f}{r.get('hit_at_5_direct', 0):>9.0%}{r.get('hit_at_5_paraphrase', 0):>10.0%}")
    print(f"\nChosen: {chosen or 'not set (run without --bm25-only to compare)'}  (saved to {target.relative_to(ROOT)})")
    missed = [r["question"] for r in per_question if r[chosen or "bm25"] is None]
    if missed:
        print("Not found in top 5 with the chosen mode:\n  - " + "\n  - ".join(missed))


if __name__ == "__main__":
    main()
