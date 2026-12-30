"""Measure search and answers on eval/questions.json.

python scripts/evaluate.py answers --split test   # slow: runs the language model, saves every answer
python scripts/evaluate.py report                 # fast: scores what is saved, writes runs/results.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from constqa import corpus
from constqa.pipeline import QA
from constqa.retrieve import METHODS, Retriever

RUNS = ROOT / "runs"
REVIEW = json.loads((ROOT / "eval/review.json").read_text(encoding="utf-8"))
QUESTIONS = json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))
MEMORY_PROMPT = """You answer questions about the Constitution of Nepal from memory.
Answer in English, in one to three plain sentences. If you do not know, reply with exactly: NOT_FOUND"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def answers(split, setups):
    from constqa.llm import LocalLLM

    qa = QA(Retriever(corpus.load()), LocalLLM())
    for setup in setups:
        path = RUNS / f"{split}-{setup}.json"
        done = read(path)
        for q in [q for q in QUESTIONS if q["split"] == split and q["id"] not in done]:
            start = time.time()
            if setup == "memory":
                raw = qa.llm(MEMORY_PROMPT, q["en"])
                row = {"text": raw, "found": "NOT_FOUND" not in raw}
            else:
                a = qa.ask(q["en" if setup == "english" else "ne"])
                row = {"text": a.text, "found": a.found, "cited": a.cited, "query": a.search_query,
                       "given": [p.ref for p in a.passages]}
            done[q["id"]] = row | {"seconds": round(time.time() - start, 1)}
            write(path, done)
        print(setup, "done", flush=True)


def wilson(k, n, z=1.96):
    """95% interval for a proportion."""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return [round(100 * (mid - half), 1), round(100 * (mid + half), 1)]


def rate(hits):
    hits = list(hits)
    return {"n": len(hits), "hits": sum(hits), "percent": round(100 * sum(hits) / len(hits), 1),
            "interval": wilson(sum(hits), len(hits))}


def correct(q, row, run):
    """The answer contains the expected fact, and nobody reading it found it wrong anyway."""
    return bool(row["found"] and re.search(q["fact"], row["text"], re.I)) and q["id"] not in REVIEW.get(run, {})


def score(split, retriever):
    qs = [q for q in QUESTIONS if q["split"] == split]
    has, hasnt = [q for q in qs if q["article"]], [q for q in qs if not q["article"]]
    out = {"search": {}, "answers": {}}
    nepali = read(RUNS / f"{split}-nepali.json")
    queries = {"english": lambda q: q["en"], "nepali as written": lambda q: q["ne"]}
    if all(q["id"] in nepali for q in has):
        queries["nepali translated"] = lambda q: nepali[q["id"]]["query"]
    for name, query in queries.items():
        for method in METHODS:
            found = [[p.ref for p in retriever.search(query(q), method, 5)] for q in has]
            out["search"][f"{name}, {method}"] = {
                f"top {k}": rate(q["article"] in f[:k] for q, f in zip(has, found)) for k in (1, 3, 5)}
    for setup in ("memory", "english", "nepali"):
        rows = read(RUNS / f"{split}-{setup}.json")
        if not all(q["id"] in rows for q in qs):
            continue
        right = [correct(q, rows[q["id"]], f"{split}-{setup}") for q in has]
        res = {"correct": rate(right),
               "wrong": rate(rows[q["id"]]["found"] and not ok for q, ok in zip(has, right)),
               "refused though answerable": rate(not rows[q["id"]]["found"] for q in has),
               "refused when unanswerable": rate(not rows[q["id"]]["found"] for q in hasnt),
               "median seconds": sorted(r["seconds"] for r in rows.values())[len(rows) // 2]}
        if setup != "memory":
            res["correct and cites the right article"] = rate(
                ok and q["article"] in rows[q["id"]]["cited"] for q, ok in zip(has, right))
        out["answers"][setup] = res
    return out


def report():
    retriever = Retriever(corpus.load())
    results = {split: score(split, retriever) for split in ("dev", "test")}
    write(RUNS / "results.json", results)
    for split, res in results.items():
        print(f"\n== {split} ==")
        for name, r in res["search"].items():
            print(f"{name:32}", "  ".join(f"{k}: {v['hits']}/{v['n']}" for k, v in r.items()))
        for name, r in res["answers"].items():
            print(f"{name:10}", "  ".join(
                f"{k}: {v['hits']}/{v['n']} {v['interval']}" if isinstance(v, dict) else f"{k}: {v}"
                for k, v in r.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["answers", "report"])
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--setups", nargs="+", default=["english", "nepali", "memory"],
                    choices=["english", "nepali", "memory"])
    args = ap.parse_args()
    answers(args.split, args.setups) if args.stage == "answers" else report()
