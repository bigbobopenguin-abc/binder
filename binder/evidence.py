"""Select passages and figures, then check the structure of model citations."""
import re
from collections import Counter
from itertools import zip_longest

from binder.retrieval import query_tokens, tokens


def search_turn(index, query, previous, limit, mode, source=None):
    """Keep independent matches and reserve room for context on short replies."""
    hits = index.search(query, limit, mode, source)
    if previous and len(query.split()) < 8:
        context = index.search(f"{previous} {query}", limit, mode, source)
        merged = {}
        for pair in zip_longest(hits, context):
            for hit in pair:
                if hit:
                    merged.setdefault(hit["id"], hit)
        hits = list(merged.values())[:limit]
    return hits


def select_figures(index, passages, cited, question, answer, limit=3):
    """Rank only illustrations on cited pages. Hide unrelated or decorative images."""
    terms = query_tokens(question)
    support = query_tokens(answer)
    ranked, seen = [], set()
    for n in cited:
        for fig in index.figures_for(passages[n-1]):
            if fig["id"] in seen:
                continue
            seen.add(fig["id"])
            words = set(tokens(fig["caption"])) - {"mk4", "printer", "prusa", "print", "screen"}
            score = sum((terms.get(w, 0) + .18 * support.get(w, 0)) *
                        index.idf.get(w, 3) for w in words)
            exact = {w for w in words if terms.get(w) == 1}
            if len(exact) >= 2:
                score += 3 * len(exact)
            if score > 0 and (not terms or words.intersection(terms) or score >= .8):
                ranked.append((score, {**fig, "evidence": f"E{n}"}))
    ranked.sort(key=lambda pair: -pair[0])
    # Do not let several weaker matches on a single page crowd out other sources.
    counts = Counter()
    selected = []
    for score, fig in ranked:
        key = fig["file"], fig["page"]
        if score < ranked[0][0] * .28 or counts[key] >= 2:
            continue
        counts[key] += 1
        selected.append(fig)
        if len(selected) == limit:
            break
    return selected


def check_answer(text, passages):
    """Reject broken evidence links before displaying the generated text.

    Valid IDs establish traceability only. Claim accuracy needs separate review.
    """
    tags = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", text)))
    allowed = {f"E{i}" for i in range(1, len(passages)+1)}
    invalid = [t for t in tags if t not in allowed]
    valid = [int(t[1:]) for t in tags if t in allowed]
    marker = text.strip().startswith(("[GENERAL]", "[NOT_FOUND]", "[CLARIFY]"))
    if invalid or (not valid and not marker):
        return valid, invalid, "The response lacked usable citations or included an unknown source."
    if "[CONFLICT]" in text and len({passages[n-1]["file"] for n in valid}) < 2:
        return valid, invalid, "The response flagged a disagreement without citing both documents."
    return valid, invalid, ""
