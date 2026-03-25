#!/usr/bin/env python
# coding: utf-8

# In[1]:


import json, re
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict, Any

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss


# In[2]:


JSONL_PATH = "collection_pdf.jsonl"
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
SHOW_PROGRESS = False


# In[3]:


BM25_K = 30
VEC_K  = 30
POOL   = 80
TOPK   = 5


# In[4]:


FORM_PATTERNS = [
    r"\bFORM\s+\d+\b",                                 # FORM 5, FORM 10, etc.
    r"\bNOTICE\s+(?:OF|TO)\b",                         # NOTICE OF / NOTICE TO ...
    r"\bSCHEDULE\s*1\s*[—-]\s*FORMS\b",                # “Schedule 1—Forms”
    r"\btemplate\b",
    r"\b[this|the]\s+form\s+(?:must|is)\b",
    r"\b\[insert\b",                                   # placeholders (e.g., [insert name])
    r"\bpart\s*[a-d]\b",                               # sections in templates
]


# In[9]:


GUIDANCE_HINTS = [
    r"\bmust give at least\b", r"\bwithin\s+\d+\s*(business\s*)?days\b",
    r"\byou can apply\b", r"\bapply to\s+vcat\b", r"\btimeframe\b",
    r"\bpenalty\b", r"\bdispute\b", r"\brefund\b", r"\breturn\b",
]


# In[11]:


FORM_INTENT_PATTERNS = [
    r"\bwhich form\b", r"\bwhat form\b", r"\bapplication form\b",
    r"\blodgement form\b", r"\bnotice of\b", r"\bform\s*\d+\b",
    r"\btemplate\b", r"\bdownload\b"
]


# In[13]:


def wants_form(q: str) -> bool:
    t = q.lower()
    return any(re.search(p, t) for p in FORM_INTENT_PATTERNS)

def is_form_like(text: str, source: str = "") -> bool:
    t = text.lower()
    # Strong signals first
    if any(re.search(p, t) for p in FORM_PATTERNS):
        return True

    # If the source explicitly says "Schedule 1—Forms", treat as form
    if "schedule 1—forms" in t or "schedule 1-forms" in t:
        return True

    # Heuristic: if a chunk has many placeholders, it's likely a form
    if t.count("[insert") >= 2:
        return True

    return False

def is_guidance_like(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in GUIDANCE_HINTS)
    


# In[15]:


raw_ids, raw_docs, raw_metas = [], [], []
with open(JSONL_PATH, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        raw_ids.append(d["id"])
        raw_docs.append(d["contents"])
        raw_metas.append(d.get("meta", {}))

print(f"Loaded {len(raw_docs)} chunks (raw).")


# In[17]:


g_ids, g_docs, g_metas = [], [], []   # guidance_or_regs
f_ids, f_docs, f_metas = [], [], []   # forms

for did, doc, meta in zip(raw_ids, raw_docs, raw_metas):
    if is_form_like(doc, meta.get("source") or ""):
        f_ids.append(did); f_docs.append(doc); f_metas.append(meta)
    else:
        g_ids.append(did); g_docs.append(doc); g_metas.append(meta)

print(f"Guidance/Regulation chunks: {len(g_docs)} | Form chunks: {len(f_docs)}")
if len(g_docs) == 0:
    print("Note: No guidance/regulation chunks detected. "
          "We made form detection stricter; if this still shows 0, your corpus may be all templates.")


# In[19]:


embedder = SentenceTransformer(EMBED_MODEL)


# In[20]:


# Guidance/Regs
g_id2idx = {did:i for i,did in enumerate(g_ids)}
g_bm25   = BM25Okapi([d.lower().split() for d in g_docs]) if g_docs else None
g_embs   = embedder.encode(g_docs, convert_to_numpy=True, batch_size=64, show_progress_bar=SHOW_PROGRESS) if g_docs else np.zeros((0, 384), dtype="float32")
if g_embs.size: faiss.normalize_L2(g_embs)
g_index  = faiss.IndexFlatIP(g_embs.shape[1]) if g_embs.size else None
if g_index is not None and g_embs.shape[0] > 0: g_index.add(g_embs)

def g_bm25_search(q, k=BM25_K):
    if not g_bm25: return []
    scores = g_bm25.get_scores(q.lower().split())
    top = np.argsort(scores)[::-1][:k]
    return [(g_ids[i], float(scores[i])) for i in top]

def g_vec_search(q, k=VEC_K):
    if g_index is None or not g_docs: return []
    qv = embedder.encode([q], convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(qv)
    sims, I = g_index.search(qv, k)
    return [(g_ids[i], float(s)) for i, s in zip(I[0], sims[0]) if i != -1]
    


# In[25]:


# Forms
f_id2idx = {did:i for i,did in enumerate(f_ids)}
f_bm25   = BM25Okapi([d.lower().split() for d in f_docs]) if f_docs else None
f_embs   = embedder.encode(f_docs, convert_to_numpy=True, batch_size=64, show_progress_bar=SHOW_PROGRESS) if f_docs else np.zeros((0, 384), dtype="float32")
if f_embs.size: faiss.normalize_L2(f_embs)
f_index  = faiss.IndexFlatIP(f_embs.shape[1]) if f_embs.size else None
if f_index is not None and f_embs.shape[0] > 0: f_index.add(f_embs)

def f_bm25_search(q, k=BM25_K):
    if not f_bm25: return []
    scores = f_bm25.get_scores(q.lower().split())
    top = np.argsort(scores)[::-1][:k]
    return [(f_ids[i], float(scores[i])) for i in top]

def f_vec_search(q, k=VEC_K):
    if f_index is None or not f_docs: return []
    qv = embedder.encode([q], convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(qv)
    sims, I = f_index.search(qv, k)
    return [(f_ids[i], float(s)) for i, s in zip(I[0], sims[0]) if i != -1]


# In[26]:


def rrf_fuse(h1, h2, K=60):
    s = defaultdict(float)
    for r,(did,_) in enumerate(h1,1): s[did]+=1/(K+r)
    for r,(did,_) in enumerate(h2,1): s[did]+=1/(K+r)
    return sorted(s.items(), key=lambda x:x[1], reverse=True)

def format_results(pairs, ids_list, docs_list, metas_list, idx_map, k=TOPK):
    out=[]
    for rank,(did,score) in enumerate(pairs[:k],1):
        i = idx_map[did]
        snip = docs_list[i][:500].replace("\n"," ")
        m = metas_list[i]
        out.append({
            "rank": rank,
            "id": did,
            "score": round(float(score),4),
            "source": m.get("source"),
            "page": m.get("page_start"),
            "url": m.get("url"),
            "snippet": snip + ("..." if len(docs_list[i])>500 else "")
        })
    return out


# In[27]:


def ask_guidance_regs(query, k=TOPK):
    bm = g_bm25_search(query, k=BM25_K)
    ve = g_vec_search(query,  k=VEC_K)
    fused = rrf_fuse(bm, ve)
    return format_results(fused[:POOL], g_ids, g_docs, g_metas, g_id2idx, k=k)

def ask_forms(query, k=TOPK):
    if not f_docs:
        return []
    bm = f_bm25_search(query, k=BM25_K)
    ve = f_vec_search(query,  k=VEC_K)
    fused = rrf_fuse(bm, ve)
    return format_results(fused[:POOL], f_ids, f_docs, f_metas, f_id2idx, k=k)

def smart_ask(query, k=TOPK, force_forms=False):
    if force_forms or wants_form(query):
        return "forms", ask_forms(query, k=k)
    else:
        return "guidance", ask_guidance_regs(query, k=k)


# In[31]:


# -------------------------
# Quick demo
# -------------------------
tests = [
    "What are my rights if the landlord increases rent unfairly?",
    "How long does a landlord have to return my bond in Victoria?",
    "Which form do I need to challenge a rent increase?"
]
for q in tests:
    kind, res = smart_ask(q, k=3)
    print("\nQ:", q, f"({kind})")
    if not res:
        print("  (no results in this index)")
    else:
        for r in res:
            print(f"[{r['rank']}] {r['source']} (p.{r['page']}) score={r['score']}")
            print(r["snippet"], "\n")


# In[33]:


# === Build `ranked` ONLY if it's missing ===
import json, itertools, numpy as np

if "ranked" not in globals() or not isinstance(globals().get("ranked"), list) or not globals()["ranked"]:
    print("`ranked` not found — creating a minimal merged list for this query.")

    # ---- 0) set/guess the query variable ----
    question = None
    for name in ("user_query", "query", "q", "question_text", "question"):
        if name in globals() and isinstance(globals()[name], str) and globals()[name].strip():
            question = globals()[name]
            break
    if not question:
        question = "What is the prescribed form for a rent increase notice in Victoria?"
    print("Question:", question)

    # ---- 1) try to detect components already in your notebook ----
    bm25_obj = None
    faiss_index = None
    sbert_model = None
    corpus_ids = None
    corpus_texts = None

    # find BM25Okapi
    try:
        from rank_bm25 import BM25Okapi
        for k, v in list(globals().items()):
            if isinstance(v, BM25Okapi):
                bm25_obj = v
                break
    except Exception:
        pass

    # find FAISS index
    try:
        import faiss
        for k, v in list(globals().items()):
            if isinstance(v, faiss.Index):
                faiss_index = v
                break
    except Exception:
        pass

    # find SentenceTransformer model
    try:
        from sentence_transformers import SentenceTransformer
        for k, v in list(globals().items()):
            if isinstance(v, SentenceTransformer):
                sbert_model = v
                break
    except Exception:
        pass

    # guess corpus ids/texts variables commonly used in RAG notebooks
    common_text_names = ["docs", "documents", "corpus_texts", "texts", "passages", "contents"]
    common_id_names   = ["ids", "doc_ids", "corpus_ids", "pids"]
    for n in common_text_names:
        if n in globals() and isinstance(globals()[n], list) and globals()[n] and isinstance(globals()[n][0], str):
            corpus_texts = globals()[n]; break
    for n in common_id_names:
        if n in globals() and isinstance(globals()[n], list) and globals()[n] and isinstance(globals()[n][0], (str,int)):
            corpus_ids = [str(x) for x in globals()[n]]; break

    # ---- 2) if BM25+FAISS+corpus are available, use them; else mini-retriever from JSONL ----
    def rrf_merge(lists, k=60):
        from collections import defaultdict
        scores, seen = defaultdict(float), {}
        for L in lists:
            for rank, item in enumerate(L, start=1):
                pid = str(item["id"])
                scores[pid] += 1.0 / (k + rank)
                if pid not in seen: seen[pid] = item
                else: seen[pid].update(item)
        out = [{"id": pid, **seen[pid], "score_rrf": s} for pid, s in scores.items()]
        out.sort(key=lambda d: d["score_rrf"], reverse=True)
        return out

    if bm25_obj and faiss_index and sbert_model and corpus_texts and corpus_ids:
        # --- use your existing in-memory components ---
        print("Using existing BM25/FAISS/components found in this notebook.")
        q_tok = question.lower().split()
        bm_scores = bm25_obj.get_scores(q_tok)
        TOPK_BM25 = min(50, len(bm_scores))
        top_bm_idx = np.argpartition(-bm_scores, TOPK_BM25-1)[:TOPK_BM25]
        top_bm = [{"id": corpus_ids[i], "text": corpus_texts[i], "score_bm25": float(bm_scores[i])} for i in top_bm_idx]

        qv = sbert_model.encode([question], normalize_embeddings=True)
        D, I = faiss_index.search(np.asarray(qv, dtype=np.float32), 50)
        top_faiss = [{"id": corpus_ids[i], "text": corpus_texts[i], "score_dense": float(D[0][j])} for j, i in enumerate(I[0])]

        ranked = rrf_merge([top_bm, top_faiss])

    else:
        # --- minimal fallback: build from JSONL quickly (no changes to earlier cells) ---
        JSONL_PATH = globals().get("JSONL_PATH") or "collection_pdf.jsonl"
        print(f"Falling back to mini-retriever over: {JSONL_PATH}")

        # load a manageable slice to keep it fast; set to None to use all
        N_DOCS = globals().get("N_DOCS", 1500)

        ids, docs = [], []
        with open(JSONL_PATH, "r") as f:
            it = itertools.islice(f, 0, None if N_DOCS is None else N_DOCS)
            for line in it:
                o = json.loads(line)
                pid = str(o.get("id") or o.get("_id") or o.get("doc_id") or o.get("pid"))
                txt = (o.get("text") or o.get("contents") or "").strip()
                if pid and txt:
                    ids.append(pid); docs.append(txt)

        print(f"Loaded {len(docs)} passages for quick retrieval.")
        # build BM25 + FAISS on the fly (small, quick)
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        import faiss

        bm25 = BM25Okapi([d.lower().split() for d in docs])
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = model.encode(docs, normalize_embeddings=True)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(np.asarray(emb, dtype=np.float32))

        # retrieve
        q_tok = question.lower().split()
        bm_scores = bm25.get_scores(q_tok)
        top_bm_idx = np.argpartition(-bm_scores, min(50, len(bm_scores)-1))[:50]
        top_bm = [{"id": ids[i], "text": docs[i], "score_bm25": float(bm_scores[i])} for i in top_bm_idx]

        qv = model.encode([question], normalize_embeddings=True)
        D, I = index.search(np.asarray(qv, dtype=np.float32), 50)
        top_faiss = [{"id": ids[i], "text": docs[i], "score_dense": float(D[0][j])} for j, i in enumerate(I[0])]

        ranked = rrf_merge([top_bm, top_faiss])

    print("`ranked` ready:", len(ranked), "items. Example keys:", list(ranked[0].keys()))
else:
    print("`ranked` already exists — leaving it untouched.")


# In[ ]:





# In[38]:


# --- GENERATE ANSWER WITH OLLAMA ---
from generation_ollama import generate_answer

# 1) set your question (or reuse an existing variable if you already have one)
question = "Which form do I need to challenge a rent increase?"

# 2) adapt your merged results -> topk (expects: list of dicts with 'id' and 'text' or 'contents')
assert "ranked" in globals() and isinstance(ranked, list) and ranked, "Run retrieval first to create `ranked`."

topk = []
for r in ranked[:8]:   # keep small for speed/faithfulness
    pid = str(r.get("id"))
    ptxt = r.get("text") or r.get("contents")
    if pid and ptxt:
        topk.append({"id": pid, "text": ptxt})

# 3) call Ollama (use a small model first; switch to llama3:8b later)
answer, cited_ids = generate_answer(
    question, topk,
    model="llama3.2:3b",     # change to "llama3:8b" when ready
    max_ctx_tokens=1500,
    max_output_tokens=200,
    temperature=0.2,
)

print("=== ANSWER ===\n", answer)
print("\nCITATIONS (passage ids):", cited_ids)


# In[40]:


# --- GENERATE ANSWER WITH OLLAMA ---
from generation_ollama import generate_answer

# 1) set your question (or reuse an existing variable if you already have one)
question = "What are my rights if the landlord increases rent unfairly?"

# 2) adapt your merged results -> topk (expects: list of dicts with 'id' and 'text' or 'contents')
assert "ranked" in globals() and isinstance(ranked, list) and ranked, "Run retrieval first to create `ranked`."

topk = []
for r in ranked[:8]:   # keep small for speed/faithfulness
    pid = str(r.get("id"))
    ptxt = r.get("text") or r.get("contents")
    if pid and ptxt:
        topk.append({"id": pid, "text": ptxt})

# 3) call Ollama (use a small model first; switch to llama3:8b later)
answer, cited_ids = generate_answer(
    question, topk,
    model="llama3.2:3b",     # change to "llama3:8b" when ready
    max_ctx_tokens=1500,
    max_output_tokens=200,
    temperature=0.2,
)

print("=== ANSWER ===\n", answer)
print("\nCITATIONS (passage ids):", cited_ids)


# In[47]:


# === Q&A LOOP (type questions, get answers) ===
import json, itertools
from generation_ollama import generate_answer

# --- 0) choose model + k here ---
MODEL = "llama3.2:3b"    # switch to "llama3:8b" when you're happy
TOPK_K = 8
JSONL_PATH = "collection_pdf.jsonl"  # used only for the fallback retriever

# --- 1) retrieval function ---
def retrieve_for_question(q: str):
    """
    Uses your existing retrieve function if present; otherwise a tiny fallback
    over collection_pdf.jsonl so it works out-of-the-box.
    Expects to return a list[dict] with keys: id, text
    """
    # A) if you already defined `retrieve_ranked` earlier, use it:
    if "retrieve_ranked" in globals():
        ranked_local = retrieve_ranked(q)
        return [{"id": str(r["id"]), "text": r.get("text") or r.get("contents", "")}
                for r in ranked_local if (r.get("text") or r.get("contents"))]

    # B) fallback: quick BM25+SBERT+FAISS over a manageable slice (works without changing your code)
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    import numpy as np, faiss

    # load a small slice so it stays snappy
    ids, docs = [], []
    with open(JSONL_PATH, "r") as f:
        for line in itertools.islice(f, 0, 2000):
            o = json.loads(line)
            pid = str(o.get("id") or o.get("_id") or o.get("doc_id") or o.get("pid"))
            txt = (o.get("text") or o.get("contents") or "").strip()
            if pid and txt:
                ids.append(pid); docs.append(txt)

    bm25 = BM25Okapi([d.lower().split() for d in docs])
    q_tok = q.lower().split()
    bm_scores = bm25.get_scores(q_tok)
    top_bm_idx = np.argpartition(-bm_scores, min(40, len(bm_scores)-1))[:40]
    top_bm = [{"id": ids[i], "text": docs[i]} for i in top_bm_idx]

    # dense + faiss
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb = m.encode(docs, normalize_embeddings=True)
    index = faiss.IndexFlatIP(emb.shape[1]); index.add(emb.astype(np.float32))
    qv = m.encode([q], normalize_embeddings=True).astype(np.float32)
    D, I = index.search(qv, 40)
    top_faiss = [{"id": ids[i], "text": docs[i]} for i in I[0]]

    # RRF merge
    from collections import defaultdict
    scores, keep = defaultdict(float), {}
    for L in (top_bm, top_faiss):
        for rank, item in enumerate(L, start=1):
            pid = item["id"]
            scores[pid] += 1.0 / (60 + rank)
            keep.setdefault(pid, item)
    ranked = [{"id": pid, **keep[pid], "score_rrf": s} for pid, s in scores.items()]
    ranked.sort(key=lambda d: d["score_rrf"], reverse=True)
    return ranked

# --- 2) id -> (source,page) map (for pretty sources) ---
id2meta = {}
with open(JSONL_PATH, "r") as f:
    for line in f:
        o = json.loads(line)
        pid = str(o.get("id") or o.get("_id") or o.get("doc_id") or o.get("pid"))
        if pid:
            id2meta[pid] = {
                "source": o.get("source") or o.get("file") or "unknown",
                "page": o.get("page"),
            }

def show_sources(cited_ids):
    print("\nSOURCES")
    seen=set()
    for cid in cited_ids:
        if cid in seen: 
            continue
        seen.add(cid)
        meta = id2meta.get(cid, {})
        print(f"- {cid}  →  {meta.get('source')} (page {meta.get('page')})")

# --- 3) loop ---
print("Ask me something about the docs. Type /exit to quit.")
while True:
    q = input("\nQ: ").strip()
    if not q or q.lower() == "/exit":
        break
    ranked_now = retrieve_for_question(q)
    topk = [{"id": str(r["id"]), "text": r["text"]} for r in ranked_now[:TOPK_K] if r.get("text")]
    answer, cited = generate_answer(q, topk, model=MODEL, max_ctx_tokens=2000, max_output_tokens=240, temperature=0.2)
    print("\n=== ANSWER ===\n", answer)
    print("\nCITATIONS:", cited)
#show_sources(cited)


# In[ ]:




