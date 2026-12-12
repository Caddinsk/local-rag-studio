"""LLM provider adapter (Ollama / OpenAI / Gemini / OpenRouter) + zero-key Extractive fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List


PROVIDER_URLS = {
    "ollama": "http://localhost:11434/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
}


def build_rag_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    lines = ["Answer the question using ONLY the numbered sources below. Cite sources inline like [1], [2].", "", "Sources:"]
    for idx, ch in enumerate(chunks, start=1):
        lines.append(f"[{idx}] {ch['citation']}\n{ch['content']}\n")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def extractive_answer(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Grounded zero-API-key fallback that summarizes the highest-ranked retrieved passages with citations."""
    if not chunks:
        return "No matching passages were found in the indexed documents. Try uploading more files or broadening your query."

    lines = [f"Grounded excerpts matching \"{question}\":", ""]
    for idx, ch in enumerate(chunks[:3], start=1):
        snippet = " ".join(ch["content"].split())
        if len(snippet) > 260:
            snippet = snippet[:257] + "..."
        lines.append(f"[{idx}] {ch['citation']}: {snippet}")
    lines.append("")
    lines.append("(Tip: switch provider to Ollama, OpenAI, Gemini, or OpenRouter in the top bar for generative synthesis.)")
    return "\n".join(lines)


def generate_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    provider: str = "extractive",
    model: str = "llama3.2",
    api_key: str = "",
    base_url: str = "",
    timeout: int = 45,
) -> Dict[str, Any]:
    prov = (provider or "extractive").lower().strip()
    if prov == "extractive" or not chunks:
        return {"answer": extractive_answer(question, chunks), "provider": "extractive", "model": "local-rrf"}

    url = base_url.strip() or PROVIDER_URLS.get(prov, PROVIDER_URLS["openai"])
    key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "") or os.environ.get("LLM_API_KEY", "")

    payload = {
        "model": model or "llama3.2",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You are a precise RAG assistant. Always cite sources as [1], [2] and never fabricate facts outside the provided context."},
            {"role": "user", "content": build_rag_prompt(question, chunks)},
        ],
    }

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["choices"][0]["message"]["content"]
        return {"answer": text, "provider": prov, "model": payload["model"]}
    except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
        fallback = extractive_answer(question, chunks)
        return {
            "answer": f"[Provider '{prov}' unavailable: {exc}]\n\n{fallback}",
            "provider": f"{prov}->extractive",
            "model": payload["model"],
        }
