# evaluation.py
from __future__ import annotations
from typing import List, Dict
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    # Use a tiny, reliable embedding model (works offline if cached)
    from sentence_transformers import SentenceTransformer
    _EMBED = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
except Exception:
    _EMBED = None  # graceful fallback

# ---------- helpers ----------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
# OLD (too strict): CITATION_RE = re.compile(r"\[p\d+\]", re.I)
CITATION_RE = re.compile(r"\[p[0-9A-Za-z_:\-]+\]", re.I)

def extract_cited_ids(answer: str):
    return re.findall(r"\[p([0-9A-Za-z_:\-]+)\]", answer or "", flags=re.I)

def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]

def _citation_ids_in_sentence(s: str) -> List[str]:
    return re.findall(r"\[p(\d+)\]", s)

def _passage_map(passages: List[Dict]) -> Dict[str, str]:
    # { '12': 'text here', ... }
    m = {}
    for p in passages:
        pid = str(p.get("id"))
        txt = (p.get("text") or p.get("contents") or "").strip()
        if pid and txt:
            m[pid] = txt
    return m

# ---------- metrics ----------
def citation_hit_rate(answer: str, passages: list[dict]) -> float:
    """
    Share of sentences that contain at least one [pID] token where ID matches a used passage.
    """
    if not answer:
        return 0.0
    used_ids = {str(p.get("id")) for p in passages}
    sents = [s.strip() for s in re.split(r"[.!?]\s+", answer) if s.strip()]
    if not sents:
        return 0.0
    hit = 0
    for s in sents:
        cited = extract_cited_ids(s)
        if any(c in used_ids for c in cited):
            hit += 1
    return hit / len(sents)


def grounding_precision(answer: str, passages: list[dict]) -> float:
    """
    Precision over cited sentences: among sentences that include a [pID],
    what fraction cite an ID that is in the supplied passages?
    """
    if not answer:
        return 0.0
    used_ids = {str(p.get("id")) for p in passages}
    sents = [s.strip() for s in re.split(r"[.!?]\s+", answer) if s.strip()]
    cited_sents = [s for s in sents if CITATION_RE.search(s)]
    if not cited_sents:
        return 0.0
    ok = 0
    for s in cited_sents:
        ids = extract_cited_ids(s)
        if any(cid in used_ids for cid in ids):
            ok += 1
    return ok / len(cited_sents)


def unsupported_facts(answer: str, passages: list[dict]) -> float:
    if not answer:
        return 1.0
    used_ids = {str(p.get("id")) for p in passages}
    sents = [s.strip() for s in re.split(r"[.!?]\s+", answer) if s.strip()]
    if not sents:
        return 1.0
    unsupported = 0
    for s in sents:
        ids = extract_cited_ids(s)
        if not ids or not any(cid in used_ids for cid in ids):
            unsupported += 1
    return unsupported / len(sents)


def qa_relevance(question: str, answer: str) -> float:
    """
    Semantic similarity between question and answer (proxy for relevance).
    """
    if _EMBED is None:
        return 0.5  # neutral fallback
    vecs = _EMBED.encode([question, answer], normalize_embeddings=True)
    return float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])

def conciseness(answer: str) -> float:
    """
    Simple length regularizer. Reward 1–3 short paragraphs; penalize very long.
    """
    chars = len(answer)
    if chars <= 1200:
        return 1.0
    if chars >= 2400:
        return 0.2
    # linear decay 1200 -> 2400
    return 1.0 - 0.8 * ((chars - 1200) / 1200.0)

def llm_faithfulness_proxy(answer: str, passages: List[Dict]) -> float:
    """
    Conservative proxy: if every sentence has ≥1 valid citation (exists in passages), 1.0 else lower.
    """
    pids = set(_passage_map(passages).keys())
    sents = _sentences(answer)
    if not sents:
        return 0.0
    per_sent = []
    for s in sents:
        ids = _citation_ids_in_sentence(s)
        per_sent.append(1.0 if ids and any(i in pids for i in ids) else 0.0)
    return float(np.mean(per_sent))

def overall_score(metrics: Dict[str, float]) -> float:
    """
    Weighted blend; tweak for your domain.
    Heavier on grounding + citations.
    """
    w = {
        "grounding_precision": 0.35,
        "citation_hit_rate":   0.25,
        "qa_relevance":        0.20,
        "conciseness":         0.10,
        "llm_faithfulness":    0.10,
    }
    return float(sum(metrics[k] * w[k] for k in w if k in metrics))

def evaluate_answer(question: str, answer: str, passages: List[Dict]) -> Dict[str, float]:
    m = {
        "grounding_precision": grounding_precision(answer, passages),
        "qa_relevance":        qa_relevance(question, answer),
        "conciseness":         conciseness(answer),
        "unsupported_facts":   unsupported_facts(answer, passages),
        "citation_hit_rate":   citation_hit_rate(answer, passages),
        "llm_faithfulness":    llm_faithfulness_proxy(answer, passages),
    }
    m["overall"] = overall_score(m)
    return m
