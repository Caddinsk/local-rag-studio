<p align="center">
  <img src="assets/banner.svg" width="100%" alt="local-rag-studio Banner" />
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-00D4FF?style=for-the-badge&labelColor=0D0D12" />
  <img alt="Zero Dependencies" src="https://img.shields.io/badge/pip%20installs-0-2DD4BF?style=for-the-badge&labelColor=0D0D12" />
  <img alt="Hybrid RAG" src="https://img.shields.io/badge/Search-FTS5%20BM25%20%2B%20RRF-FFFFFF?style=for-the-badge&labelColor=0D0D12" />
  <img alt="OpenAI Compat" src="https://img.shields.io/badge/API-OpenAI%20%2Fv1%2Fchat%2Fcompletions-0D0D12?style=for-the-badge" />
</p>

---

## 🇺🇸 Overview / 🇧🇷 Visão Geral

**local-rag-studio** is a complete, **zero-dependency Hybrid RAG Engine, OpenAI-Compatible RAG Proxy & Noir Web Studio** written in pure Python 3 standard library + SQLite.  
Drop in Markdown, docs, or codebases and chat with them using **Ollama local, OpenAI, Gemini, OpenRouter, or 100% Offline Extractive Mode** — with **clickable line-highlighted citations (`file.md#L12-L24`)**, a live **Search Debugger (Hybrid vs BM25 vs Vector)**, multi-turn memory, and Markdown export.

> 🇧🇷 **Estúdio RAG Híbrido 100% Local em 1 comando (zero Docker, zero `pip install`)** — busca híbrida real (**SQLite FTS5 BM25 + Vetor TF-IDF + Reciprocal Rank Fusion**), **Search Debugger ao vivo**, citações clicáveis com destaque de linhas, memória multi-turno, exportação `.md` e **endpoint OpenAI-compatível (`/v1/chat/completions`)** para plugar qualquer SDK ou editor!

---

## ✨ Key Features
- **Hybrid Retrieval + Live Debugger:** Compare **Hybrid RRF**, **BM25 Only**, and **Vector Only** side-by-side with live score bars and latency readout.
- **Heading- & Line-Aware Chunker:** Preserves Markdown section headings and exact `start_line–end_line` ranges; clicking any citation opens a full syntax modal highlighting the exact cited lines.
- **OpenAI-Compatible RAG API (`POST /v1/chat/completions`):** Point any OpenAI SDK or client at `http://127.0.0.1:8765/v1` for instant RAG over your local knowledge base.
- **Zero-Key Offline Mode + Multi-Provider:** Works immediately out-of-the-box with grounded extractive citations — or switch to **Ollama (`localhost:11434`), OpenAI, Gemini, or OpenRouter** in one click.
- **Multi-Turn Memory, Paste Text, Folder Ingest & Markdown Export:** Everything persisted cleanly in a single SQLite file.

---

## 🚀 Quick Start (1 Command!)

```bash
git clone https://github.com/Caddinsk/local-rag-studio.git
cd local-rag-studio

# Start with bundled sample docs ready to query immediately:
python app.py --ingest samples/
```

Open **http://127.0.0.1:8765** in your browser.

### Drop-In OpenAI-Compatible RAG API
```bash
curl -X POST http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-rag","provider":"extractive","messages":[{"role":"user","content":"How does Reciprocal Rank Fusion work?"}]}'
```

## 🧪 Tests
```bash
python -m unittest discover -s tests -v
```

## License
MIT — Copyright (c) 2026 Caddinsk.
