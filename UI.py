# Create a Streamlit app that connects a backend retriever + generator to a clean UI like the screenshot.
# It is defensive about imports (tries multiple module names) and has quick FAQs + topic popovers.
from textwrap import dedent
from pathlib import Path

import os
import sys
from typing import List, Dict, Any, Optional

import streamlit as st
# ---- generator compatibility wrapper ----
import inspect

# Try to import your generator module under common names
gen_mod = None
for name in ("generation_ollama", "generation", "generator"):
    try:
        gen_mod = __import__(name)
        break
    except Exception:
        pass

# Find a callable: generate_answer / generate
_gen_fn = None
if gen_mod:
    _gen_fn = getattr(gen_mod, "generate_answer", None) or getattr(gen_mod, "generate", None)

def safe_generate_answer(query: str, context: str = "", system_prompt: str = "") -> str:

    """
    Calls your generator function regardless of its signature:
    - (query)
    - (query, context)
    - (query, context, system_prompt)
    - keyword-based versions
    """
    if _gen_fn is None:
        return "(DEMO) No generator found. Ensure generation_ollama.py is importable."

    try:
        sig = inspect.signature(_gen_fn)
        params = sig.parameters

        # prefer keyword calls if available
        kwargs = {}
        if "query" in params:
            kwargs["query"] = query
        # common alternates
        if "prompt" in params and "query" not in params:
            kwargs["prompt"] = query
        if "context" in params:
            kwargs["context"] = context
        if "ctx" in params and "context" not in params:
            kwargs["ctx"] = context
        if "system_prompt" in params:
            kwargs["system_prompt"] = system_prompt
        if "sys_prompt" in params and "system_prompt" not in params:
            kwargs["sys_prompt"] = system_prompt

        # If we built kwargs, use them; else fall back to positional trials
        if kwargs:
            return _gen_fn(**kwargs)

        # Positional fallbacks
        try:
            return _gen_fn(query, context, system_prompt)
        except TypeError:
            try:
                return _gen_fn(query, context)
            except TypeError:
                return _gen_fn(query)
    except Exception as e:
        return f"(Generator error) {e}"

# -----------------------------
# Defensive imports (works with your filenames)
# -----------------------------
def _try_import():
    gen = None
    ret = None

    # Generation module
    for name in ["generation_ollama", "generation", "generator"]:
        try:
            gen = __import__(name)
            break
        except Exception:
            pass

    # Retriever / BM25+Vector+RRF module
    for name in ["bm_vector_rrf", "bm_vector_rrf_converted", "retriever", "search"]:
        try:
            ret = __import__(name)
            break
        except Exception:
            pass

    return gen, ret

GEN_MOD, RET_MOD = _try_import()

# -----------------------------
# Hooks expected from your backend
# (Override here if your function names differ)
# -----------------------------
def _default_generate_answer(query: str, context: str = "", system_prompt: str = "") -> str:
    # Fallback if your generation module isn't found.
    return f"(DEMO) You asked: '{query}'.\n\nNo generator module found; wire your function in app.py:generate_answer()."

def _default_retrieve(query: str, k: int = 5) -> List[Dict[str, Any]]:
    # Fallback if your retriever module isn't found.
    return [{"id": i, "score": 1.0/(i+1), "text": f"(DEMO doc {i+1}) Context snippet for '{query}'."} for i in range(3)]

# Map to your real functions if present
if GEN_MOD is not None:
    # Most common patterns – adapt if needed
    generate_answer = getattr(GEN_MOD, "generate_answer", None) or getattr(GEN_MOD, "generate", None) or _default_generate_answer
else:
    generate_answer = _default_generate_answer

if RET_MOD is not None:
    retrieve = getattr(RET_MOD, "retrieve", None) or getattr(RET_MOD, "search", None) or _default_retrieve
else:
    retrieve = _default_retrieve

# -----------------------------
# UI Helpers
# -----------------------------
APP_TITLE = "Student Tenancy Advice Bot"
APP_SUBTITLE = "Answers taken from Victorian Residential Tenancy guidance. Quick answers to rental FAQs."

QUICK_FAQS = [
    "How much notice do I need to give to end a periodic lease?",
    "What counts as an urgent repair in Victoria?",
    "When must my bond be lodged with the RTBA?"
]

TOPIC_PRESETS = {
    "Notice period": [
        "How much notice must a renter give to vacate?",
        "How much notice must a rental provider give to end a lease?",
        "What happens if notice is not in writing?"
    ],
    "Urgent repairs": [
        "What qualifies as an urgent repair?",
        "Can I arrange urgent repairs myself?",
        "How fast must urgent repairs be done?"
    ],
    "Bond & RTBA": [
        "What is the maximum bond allowed?",
        "When must the bond be lodged with RTBA?",
        "How do I claim my bond back?"
    ],
    "Pets": [
        "Do I need permission to keep a pet?",
        "Can a rental provider refuse a pet request?",
        "What happens if a pet causes damage?"
    ],
    "Inspections": [
        "How often can the rental provider inspect the property?",
        "What notice period is required for inspections?",
        "Can I refuse an inspection time?",
    ],
}

# -----------------------------
# Page config & simple CSS to mimic the screenshot
# -----------------------------
st.set_page_config(page_title=APP_TITLE, page_icon="🏠", layout="wide")

st.markdown(
    """
    <style>
    .top-card {
        background: #FFF6D6;
        border: 1px solid #F0D58E;
        padding: 16px;
        border-radius: 12px;
        margin-bottom: 6px;
    }
    .muted {
        color: #666; font-size: 0.9rem;
    }
    .chip {
        display: inline-block;
        padding: 8px 10px;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        margin-right: 8px;
        background: white;
    }
    .credit {
        font-size: 0.8rem; color: #888;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar: Quick FAQs + Credits
# -----------------------------
with st.sidebar:
    st.subheader("Quick FAQs")
    for q in QUICK_FAQS:
        if st.button(q, use_container_width=True):
            st.session_state._prefill = q

    st.write("---")
    st.caption("Credits")
    st.markdown('<span class="credit">Group 75 — made with effort ✨</span>', unsafe_allow_html=True)

# -----------------------------
# Header / Hero
# -----------------------------
st.markdown(f"<div class='top-card'><h3 style='margin:0;'>{APP_TITLE}</h3>"
            f"<div class='muted'>{APP_SUBTITLE}</div></div>",
            unsafe_allow_html=True)

# Topic chips with popovers/expanders
topic_cols = st.columns(len(TOPIC_PRESETS))
for i, (topic, prompts) in enumerate(TOPIC_PRESETS.items()):
    with topic_cols[i]:
        # Try popover (newer Streamlit), else fallback to expander
        try:
            pop = st.popover(topic)
            with pop:
                for p in prompts:
                    if st.button(p, key=f"{topic}-{p}"):
                        st.session_state._prefill = p
        except Exception:
            with st.expander(topic, expanded=False):
                for p in prompts:
                    if st.button(p, key=f"{topic}-{p}"):
                        st.session_state._prefill = p

st.divider()

# -----------------------------
# Chat state
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "_prefill" not in st.session_state:
    st.session_state._prefill = ""

# Render existing messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Input
user_query = st.chat_input("Type your question…", key="chat_input", max_chars=2000)
if st.session_state._prefill and (user_query is None or user_query.strip() == ""):
    # Show the prefilled suggestion in the input hint area
    user_query = st.session_state._prefill
    st.session_state._prefill = ""

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Retrieve context
    with st.spinner("Searching tenancy guidance…"):
        try:
            topk = retrieve(user_query, k=6)  # expects list of dicts with "text" and maybe "score"
        except TypeError:
            # If your function signature is different, be forgiving
            topk = retrieve(user_query)

    context_blocks = []
    if isinstance(topk, list):
        for hit in topk:
            txt = hit.get("text") if isinstance(hit, dict) else str(hit)
            if txt:
                context_blocks.append(txt)

    context_text = "\n\n".join(context_blocks)

    # --- after you've built `topk` from `retrieve(user_query, k=6)` ---

    # Build passages list from retriever hits
    passages = []
    for hit in (topk or []):
        if isinstance(hit, dict):
            txt = hit.get("text") or hit.get("content") or hit.get("chunk")
        else:
            txt = str(hit)
        if txt:
            passages.append(txt)

    context_text = "\n\n".join(passages)

    # Smart call that adapts to your generator signature
    import inspect


    def call_generator(query: str, passages_list, ctx_text: str) -> str:
        try:
            sig = inspect.signature(generate_answer)
            params = sig.parameters

            # Prefer named kwargs where available
            kwargs = {}
            if "query" in params:
                kwargs["query"] = query

            # If the function wants passages, provide them
            if "passages" in params:
                kwargs["passages"] = passages_list

            # Provide context if supported
            if "context" in params:
                kwargs["context"] = ctx_text
            elif "ctx" in params and "context" not in params:
                kwargs["ctx"] = ctx_text

            # Provide system prompt if supported
            if "system_prompt" in params:
                kwargs["system_prompt"] = "You are a tenancy advice assistant for Victoria, AU."
            elif "sys_prompt" in params:
                kwargs["sys_prompt"] = "You are a tenancy advice assistant for Victoria, AU."

            if kwargs:
                return generate_answer(**kwargs)

            # Fallback attempts by position
            try:
                return generate_answer(query, passages_list, "You are a tenancy advice assistant for Victoria, AU.")
            except TypeError:
                try:
                    return generate_answer(query, ctx_text)
                except TypeError:
                    return generate_answer(query)
        except Exception as e:
            return f"(Generator error) {e}"


    # In your chat_message("assistant") block:
    answer = call_generator(user_query, passages, context_text)
    st.markdown(answer if isinstance(answer, str) else str(answer))

    # Generate answer (pass context)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                answer = generate_answer(user_query, context=context_text, system_prompt="You are a tenancy advice assistant for Victoria, AU. Cite relevant acts/guides when possible.")
            except TypeError:
                # If your function signature is different
                answer = safe_generate_answer(
                    user_query,
                    context=context_text if 'context_text' in locals() else "",
                    system_prompt="You are a tenancy advice assistant for Victoria, AU."
                )

        st.markdown(answer if isinstance(answer, str) else str(answer))
    st.session_state.messages.append({"role": "assistant", "content": answer if isinstance(answer, str) else str(answer)})

# Footer mini help
st.caption("Demo UI. Replace fallback functions with your real backend in this file (see generate_answer / retrieve).")


