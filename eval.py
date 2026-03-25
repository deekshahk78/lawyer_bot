# eval.py
# Ask a question → retrieve → generate → evaluate
# Prints your 6 metrics and saves CSV + per-run JSON.

from __future__ import annotations
import os, sys, json, argparse, csv, time, re
from typing import Dict, List, Any
import pandas as pd, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.append(HERE)

# --- your modules
try:
    from bm_vector_rrf import retrieve_for_question          # -> List[{"id","text","score"}]
except Exception as e:
    print("[eval] ERROR importing bm_vector_rrf:", e, flush=True)
    sys.exit(1)

try:
    from generation_ollama import generate_answer             # -> (answer: str, used_ctx_ids: List[str])
except Exception as e:
    print("[eval] ERROR importing generation_ollama:", e, flush=True)
    sys.exit(1)

try:
    # Must return exactly these keys:
    # grounding_precision, qa_relevance, conciseness, unsupported_facts, citation_hit_rate, llm_faithfulness
    from evaluation import evaluate_answer
except Exception as e:
    print("[eval] ERROR importing evaluation:", e, flush=True)
    sys.exit(1)

# ---- defaults/paths ----
DEF_MODEL = "llama3:8b"      # you have this locally
DEF_OUT_CSV = os.path.join(HERE, "live_eval_log.csv")
DEF_OUT_JSON_DIR = os.path.join(HERE, "live_eval_runs")

CSV_FIELDS = [
    "ts", "model", "question", "answer",
    "grounding_precision", "qa_relevance", "conciseness",
    "unsupported_facts", "citation_hit_rate", "llm_faithfulness",
    "retrieved_topk_ids", "used_ctx_ids"
]

EXIT_WORDS = {"/exit", "exit", "quit", ":q"}


def write_csv_row(rec: Dict[str, Any], csv_path: str):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        row = {k: rec.get(k, "") for k in CSV_FIELDS}
        w.writerow(row)


def run_once(question: str, model: str, topk: int, out_csv: str | None, out_json_dir: str | None) -> Dict[str, Any]:
    ts = time.strftime("%Y%m%d-%H%M%S")

    # 1) Retrieve
    ranked = retrieve_for_question(question) or []
    top = [{"id": str(r["id"]), "text": r.get("text", "")} for r in ranked[:topk] if r.get("text")]

    # 2) Generate (robust; never crash)
    try:
        answer, used_ctx_ids = generate_answer(
            question,
            top,
            model=model,
            temperature=0.1,
            max_ctx_tokens=1800,
            max_output_tokens=220,
        )
    except Exception as e:
        answer, used_ctx_ids = f"I couldn’t generate an answer due to an error: {e}", []

    # 3) Evaluate (your 6 metrics) - robust
    try:
        mets = evaluate_answer(question, answer, top) or {}
    except Exception as e:
        mets = {
            "grounding_precision": 0.0,
            "qa_relevance": 0.0,
            "conciseness": 0.0,
            "unsupported_facts": 1.0,
            "citation_hit_rate": 0.0,
            "llm_faithfulness": 0.0,
        }
        print(f"[eval] evaluate_answer() error: {e}", flush=True)

    # 4) Record
    rec = {
        "ts": ts,
        "model": model,
        "question": question,
        "answer": answer,
        "retrieved_topk_ids": ";".join([str(r.get("id")) for r in ranked[:topk]]),
        "used_ctx_ids": ";".join([str(x) for x in (used_ctx_ids or [])]),
        **mets,
    }

    # 5) Console output
    print("\n=== ANSWER ===", flush=True)
    print((answer or "").strip(), flush=True)
    print("\n=== METRICS ===", flush=True)
    for k in [
        "grounding_precision",
        "qa_relevance",
        "conciseness",
        "unsupported_facts",
        "citation_hit_rate",
        "llm_faithfulness",
    ]:
        v = rec.get(k, "")
        if isinstance(v, (int, float)):
            print(f"{k}: {v:.3f}", flush=True)
        else:
            print(f"{k}: {v}", flush=True)

    # 6) Persist
    if out_csv:
        write_csv_row(rec, out_csv)
    if out_json_dir:
        os.makedirs(out_json_dir, exist_ok=True)
        jpath = os.path.join(out_json_dir, f"{ts}.json")
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)

    where = []
    if out_csv: where.append(f"CSV {out_csv}")
    if out_json_dir: where.append(f"JSON {os.path.join(out_json_dir, ts + '.json')}")
    if where:
        print("\nSaved → " + " | ".join(where), flush=True)

    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", help="Ask a single question; omit for interactive mode.")
    ap.add_argument("--model", default=DEF_MODEL, help="Ollama model name (e.g., llama3:8b, llama3.2:3b)")
    ap.add_argument("--k", type=int, default=8, help="Top-k passages to feed to the generator (suggest 8–10)")
    ap.add_argument("--out_csv", default=DEF_OUT_CSV, help="Path to CSV log ('' to disable)")
    ap.add_argument("--out_json_dir", default=DEF_OUT_JSON_DIR, help="Folder for per-run JSON files ('' to disable)")
    args = ap.parse_args()

    # normalize outputs (empty string disables)
    out_csv = args.out_csv if args.out_csv.strip() else None
    out_json_dir = args.out_json_dir if args.out_json_dir.strip() else None

    # single-shot mode
    if args.question:
        q = args.question.strip()
        if q.lower() in EXIT_WORDS or not q:
            print("[eval] exit.", flush=True)
            sys.exit(0)
        run_once(q, args.model, args.k, out_csv, out_json_dir)
        return

    # interactive mode
    print("Interactive mode. Type your question (or /exit to quit).")
    print("Commands: /last, /summary, /tail N")
    while True:
        try:
            q = input("\nQ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[eval] exit.");
            break
        if not q: print("[eval] exit."); break
        cmd = q.lower().split()
        if cmd[0] in {"/exit", "exit", "quit", ":q"}:
            print("[eval] exit.");
            break
        if cmd[0] == "/last":
            print_last_json(out_json_dir);
            continue
        if cmd[0] == "/summary":
            print_summary(out_csv);
            continue
        if cmd[0] == "/tail":
            n = int(cmd[1]) if len(cmd) > 1 and cmd[1].isdigit() else 5
            print_tail(out_csv, n);
            continue
        run_once(q, args.model, args.k, out_csv, out_json_dir)


def print_last_json(out_json_dir: str):
    if not out_json_dir or not os.path.isdir(out_json_dir):
        print("[eval] No JSON dir found."); return
    files = sorted(os.listdir(out_json_dir))
    if not files: print("[eval] No runs yet."); return
    path = os.path.join(out_json_dir, files[-1])
    with open(path, "r", encoding="utf-8") as f: print(f.read())
    print(f"[eval] Shown → {path}")

def print_summary(csv_path: str):
    if not csv_path or not os.path.exists(csv_path):
        print("[eval] No CSV log yet."); return
    df = pd.read_csv(csv_path)
    cols = ["grounding_precision","qa_relevance","conciseness",
            "unsupported_facts","citation_hit_rate","llm_faithfulness"]
    cols = [c for c in cols if c in df.columns]
    if not cols: print("[eval] No metric columns found in CSV."); return
    s = df[cols].mean(numeric_only=True)
    print("\n=== SUMMARY (macro averages) ===")
    for k, v in s.items(): print(f"{k}: {float(v):.3f}")
    print("Rows:", len(df))

def print_tail(csv_path: str, n: int = 5):
    if not csv_path or not os.path.exists(csv_path):
        print("[eval] No CSV log yet."); return
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    lines = lines[-n:] if len(lines) >= n else lines
    print("\n=== CSV tail ==="); [print(x.rstrip()) for x in lines]


if __name__ == "__main__":
    main()
