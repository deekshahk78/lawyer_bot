# generation_ollama.py
"""
Generation module for Tenancy Chatbot.
Standardises function signature so the UI can always call:
    generate_answer(query, context="", system_prompt="", passages=None)
"""

from typing import List, Optional
import ollama  # make sure you pip install ollama

def _call_ollama(prompt: str, model: str = "llama3") -> str:
    """
    Low-level helper to call Ollama.
    Replace model name with your installed model (e.g. 'mistral', 'llama3').
    """
    try:
        response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]
    except Exception as e:
        return f"(Error calling Ollama: {e})"

def generate_answer(
    query: str,
    context: str = "",
    system_prompt: str = "You are a tenancy advice assistant for Victoria, AU.",
    passages: Optional[List[str]] = None,
) -> str:
    """
    Main generator wrapper. Works with both context string and passages list.
    """
    if passages is None:
        passages = [context] if context else []

    # Build prompt
    context_text = "\n\n".join(passages)
    full_prompt = f"""{system_prompt}

Question: {query}

Relevant Information:
{context_text}

Answer:"""

    return _call_ollama(full_prompt)
