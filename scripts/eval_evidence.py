"""Offline component checks. Use --answers only with an approved model deployment."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from binder import llm
from binder.evidence import check_answer, select_figures
from binder.retrieval import active_mode, get_index


def evaluate(ix, cases):
    scoped, figures = [], []
    for question, expected in cases["scoped"]:
        target = ix.by_id[expected]
        hits = ix.search(question, 5, "bm25", target["file"])
        ids = [h["id"] for h in hits]
        scoped.append(dict(question=question, expected=expected, first=ids[0] if ids else None,
                           rank=ids.index(expected)+1 if expected in ids else None))
    by_id = {f["id"]: f for f in ix.figures}
    for question, expected in cases["figures"]:
        target = by_id[expected]
        page = next(p for p in ix.passages if p["file"] == target["file"]
                    and p["page"] == target["page"])
        old = next(f["id"] for f in ix.figures if f["file"] == page["file"]
                   and f["page"] == page["page"])
        selected = select_figures(ix, [page], [1], question, "")
        first = selected[0]["id"] if selected else None
        figures.append(dict(question=question, expected=expected, first=first, previous=old))
    return {
        "scope": "Development cases. Document or cited page supplied. No model generation.",
        "scoped": {"n": len(scoped), "top1": sum(r["rank"] == 1 for r in scoped),
                   "top5": sum(bool(r["rank"]) for r in scoped), "cases": scoped},
        "figures": {"n": len(figures), "top1": sum(r["first"] == r["expected"] for r in figures),
                    "previous_top1": sum(r["previous"] == r["expected"] for r in figures),
                    "cases": figures},
    }


def answer_review(ix):
    """Capture raw model outputs for human grading before fallback can hide errors."""
    if not llm.configured():
        sys.exit("No model configured. No requests sent.")
    cases = json.loads((ROOT / "tests/retrieval_questions.json").read_text(encoding="utf-8"))["questions"]
    cases += [
        {"question": "What is this specific printer's serial number?", "marker": "[NOT_FOUND]"},
        {"question": "When did my workshop last replace this printer's nozzle?", "marker": "[NOT_FOUND]"},
        {"question": "Which temperature should I use?", "marker": "[CLARIFY]"},
    ]
    path = ROOT / "answer_review.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for case in cases:
            q = case["question"]
            hits = ix.search(q, 8, active_mode())
            text = "".join(llm.stream_answer(q, [], hits))
            valid, invalid, warning = check_answer(text, hits)
            evidence = [hits[n-1] for n in valid]
            expected = {(e["file"], p) for e in case.get("expected", []) for p in e["pages"]}
            cited = {(h["file"], h["page"]) for h in evidence}
            row = dict(case=case, model=llm.MODEL, mode=hits[0]["mode"] if hits else None,
                       answer=text, citations=valid, invalid=invalid, warning=warning,
                       expected_source_hit=bool(cited & expected) if expected else None,
                       expected_marker_hit=text.strip().startswith(case["marker"]) if "marker" in case else None,
                       passages=[{k:p[k] for k in ("file","where","text")} for p in hits],
                       figures=[f["id"] for f in select_figures(ix, hits, valid, q, text)],
                       reviewer=dict(correct=None, supported=None, complete=None, figures_relevant=None, notes=""))
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
    print(f"Grade {len(cases)} responses in {path.name} before reporting accuracy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="Send 43 questions with evidence to the configured model")
    args = parser.parse_args()
    index = get_index()
    if args.answers:
        answer_review(index)
    else:
        cases = json.loads((ROOT / "tests/evidence_cases.json").read_text(encoding="utf-8"))
        result = evaluate(index, cases)
        (ROOT / "data/evidence_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        for name in ("scoped", "figures"):
            print(name, {k:v for k,v in result[name].items() if k != "cases"})
            for row in result[name]["cases"]:
                if row["expected"] != row["first"]:
                    print("Miss:", row)
