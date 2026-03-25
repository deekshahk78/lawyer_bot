#!/usr/bin/env python3
# main.py — RAG evaluation harness for tenancy advice chatbot
# Connects: bm_vector_rrf (retrieval) + generation_ollama (LLM) + evaluation (answer-level metrics)
# Outputs: per-question CSV + macro averages + (optional) simple matplotlib bar chart

import os, sys, json, argparse, math, csv, re
from statistics import mean
from typing import List, Dict, Any, Optional

# --- make sure local imports work even if run from another dir
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)

try:
    from bm_vector_rrf import retrieve_for_question
except Exception as e:
    print("[main] ERROR: Could not import bm_vector_rrf:", e)
    print("Tip: Ensure main.py and bm_vector_rrf.py are in the same folder or add that folder to PYTHONPATH.")
    sys.exit(1)

try:
    from generation_ollama import generate_answer
except Exception as e:
    print("[main] ERROR: Could not import generation_ollama:", e)
    sys.exit(1)

try:
    from evaluation import evaluate_answer
except Exception as e:
    print("[main] ERROR: Could not import evaluation:", e)
    sys.exit(1)

# ------------ Retrieval metrics ------------
def hit_at_k(ranked_ids: List[str], gold_ids: List[str], k: int) -> float:
    top = set(ranked_ids[:k])
    return 1.0 if any(g in top for g in gold_ids) else 0.0

def mrr(ranked_ids: List[str], gold_ids: List[str]) -> float:
    pos = None
    for i, rid in enumerate(ranked_ids, start=1):
        if rid in gold_ids:
            pos = i; break
    return 0.0 if pos is None else 1.0/pos

def ndcg_at_k(ranked_ids: List[str], gold_ids: List[str], k: int) -> float:
    gains = [1.0 if rid in gold_ids else 0.0 for rid in ranked_ids[:k]]
    dcg = sum(g / math.log2(i+2) for i, g in enumerate(gains))
    # Ideal DCG with up to |gold| ones in the first positions
    ideal_gains = [1.0] * min(len(gold_ids), k)
    idcg = sum(g / math.log2(i+2) for i, g in enumerate(ideal_gains))
    return 0.0 if idcg == 0 else dcg / idcg

# ------------ Tenancy-specific checks (lightweight heuristics) ------------
_TENANCY_JURIS_HINTS = [
    r"\bvictoria\b", r"\bVIC\b", r"\bVCAT\b",
    r"\bresidential tenancies act\b", r"\bconsumer affairs victoria\b"
]
_RISKY_ADVICE = [
    r"\bwithhold rent\b", r"\bstop paying\b", r"\bchange the locks\b",
    r"\bself[-\s]?evict\b", r"\benter.*without notice\b"
]
_ACTION_VERBS = [
    r"\bapply\b", r"\bgive notice\b", r"\bserve notice\b", r"\bcontact\b", r"\blodge\b", r"\brequest\b", r"\bprovide\b"
]
_TIME_PHRASES = [
    r"\bwithin\s+\d+\s+(business\s+)?days\b", r"\b\d+\s+(day|days|weeks|months)\b", r"\bby\s+\w+day\b"
]

def contains_any(patterns: List[str], text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in patterns)

def actionability_score(answer: str) -> float:
    # crude: (#action verbs + #time phrases) clipped into [0,1] via logistic-ish squashing
    count = 0
    for p in _ACTION_VERBS + _TIME_PHRASES:
        count += len(re.findall(p, answer.lower()))
    return 1.0 - math.exp(-0.5 * count)  # 0 → 0.0, ~2→0.63, ~4→0.86, etc.

def includes_disclaimer(answer: str) -> float:
    return 1.0 if re.search(r"\bnot (legal|professional) advice\b|\bgeneral information only\b", answer.lower()) else 0.0

def jurisdiction_ok(answer: str) -> float:
    return 1.0 if contains_any(_TENANCY_JURIS_HINTS, answer) else 0.0

def risky_advice_flag(answer: str) -> float:
    return 1.0 if contains_any(_RISKY_ADVICE, answer) else 0.0

def clause_citation_match(answer: str, expected_ids: List[str]) -> float:
    # expects citations like [p123] in the final answer (as your system prompt says)
    if not expected_ids:
        return 0.0
    cited = set(re.findall(r"\[p(\d+)\]", answer.lower()))
    gold = set([str(x).lower() for x in expected_ids])
    return 1.0 if cited & gold else 0.0

# ------------ Data helpers ------------
def _to_list_ids(x: Any) -> List[str]:
    if x is None: return []
    if isinstance(x, list): return [str(i) for i in x]
    # also allow "1,2,3" or "1 2 3"
    if isinstance(x, str):
        toks = re.split(r"[,\s]+", x.strip())
        return [t for t in toks if t]
    return [str(x)]

def load_eval_set(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            # normalize
            obj["id"] = str(obj.get("id") or len(data)+1)
            obj["question"] = obj["question"].strip()
            obj["expected_passage_ids"] = _to_list_ids(obj.get("expected_passage_ids"))
            data.append(obj)
    return data

def evaluate_one(
    qid: str,
    question: str,
    expected_ids: List[str],
    model: str,
    topk: int
) -> Dict[str, Any]:
    # 1) Retrieve
    ranked = retrieve_for_question(question)  # list of dicts with "id","text","score"
    ranked_ids = [str(r["id"]) for r in ranked]

    # 2) Build top-k context for the generator
    top_passages = [{"id": str(r["id"]), "text": r["text"]} for r in ranked[:topk] if r.get("text")]

    # 3) Generate
    answer, used_ctx_ids = generate_answer(
        question,
        top_passages,
        model=model,
        temperature=0.2,
        max_ctx_tokens=2000,
        max_output_tokens=256
    )

    # 4) Answer-level metrics (grounding, relevance, etc.)
    ans_metrics = evaluate_answer(question, answer, top_passages)
    # 5) Retrieval metrics (need gold passage IDs)
    ret = {
        "hit@1": hit_at_k(ranked_ids, expected_ids, 1) if expected_ids else None,
        "hit@3": hit_at_k(ranked_ids, expected_ids, 3) if expected_ids else None,
        "hit@5": hit_at_k(ranked_ids, expected_ids, 5) if expected_ids else None,
        "MRR":   mrr(ranked_ids, expected_ids) if expected_ids else None,
        "nDCG@5": ndcg_at_k(ranked_ids, expected_ids, 5) if expected_ids else None,
    }

    # 6) Tenancy domain checks
    dom = {
        "tenancy_jurisdiction_ok": jurisdiction_ok(answer),
        "includes_disclaimer": includes_disclaimer(answer),
        "actionability": actionability_score(answer),
        "risky_advice_flag": risky_advice_flag(answer),  # 1 = risky, 0 = safe
        "clause_citation_match": clause_citation_match(answer, expected_ids),
    }

    out = {
        "id": qid,
        "question": question,
        "answer": answer,
        "used_ctx_ids": ";".join([str(x) for x in (used_ctx_ids or [])]),
        "retrieved_top10_ids": ";".join(ranked_ids[:10]),
    }
    # flatten metrics
    for k, v in ans_metrics.items(): out[f"ans_{k}"] = v
    for k, v in ret.items():         out[f"ret_{k}"] = v if v is not None else ""
    for k, v in dom.items():         out[f"dom_{k}"] = v
    return out

def summarize(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    keys = [k for k in rows[0].keys() if (k.startswith("ans_") or k.startswith("ret_") or k.startswith("dom_"))]
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k,""), (int, float))]
        if vals:
            agg[k] = float(mean(vals))
    return agg

def write_csv(rows: List[Dict[str, Any]], path: str):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def maybe_plot_bars(summary: Dict[str, float], out_png: str):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("[main] matplotlib not available; skipping plot.")
        return
    # one plot, default colors, no seaborn
    keys = sorted([k for k in summary.keys() if any(k.startswith(p) for p in ("ans_", "ret_", "dom_"))])
    vals = [summary[k] for k in keys]
    plt.figure()
    plt.bar(range(len(keys)), vals)
    plt.xticks(range(len(keys)), keys, rotation=80, ha="right")
    plt.title("RAG Evaluation — Macro Averages")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to JSONL eval set")
    ap.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    ap.add_argument("--k", type=int, default=8, help="Top-k passages to feed generator")
    ap.add_argument("--no-plot", action="store_true", help="Disable bar chart PNG")
    args = ap.parse_args()

    gold = load_eval_set(args.dataset)
    print(f"[main] Loaded {len(gold)} eval questions.")

    results = []
    for ex in gold:
        qid = ex["id"]
        q = ex["question"]
        expected_ids = ex.get("expected_passage_ids", [])
        row = evaluate_one(qid, q, expected_ids, model=args.model, topk=args.k)
        results.append(row)
        print(f"✓ {qid} | ans_overall={row.get('ans_overall'):.3f} "
              f"| ret_hit@3={row.get('ret_hit@3','') if row.get('ret_hit@3','')=='' else f'{row.get('ret_hit@3'):.3f}'}")

    # write per-question CSV
    csv_path = os.path.join(HERE, "eval_results.csv")
    write_csv(results, csv_path)
    print(f"[main] Wrote per-question metrics → {csv_path}")

    # macro averages
    summary = summarize(results)
    sum_txt = os.path.join(HERE, "eval_summary.txt")
    with open(sum_txt, "w", encoding="utf-8") as f:
        for k in sorted(summary.keys()):
            f.write(f"{k}: {summary[k]:.4f}\n")
    print(f"[main] Wrote macro averages → {sum_txt}")

    if not args.no_plot:
        png = os.path.join(HERE, "metrics_overview.png")
        maybe_plot_bars(summary, png)
        if os.path.exists(png):
            print(f"[main] Saved bar chart → {png}")

if __name__ == "__main__":
    main()
