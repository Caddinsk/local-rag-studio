<p align="center">
  <img src="assets/banner.svg" width="100%" alt="local-rag-studio Banner" />
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-00D4FF?style=for-the-badge&labelColor=0D0D12" />
  <img alt="Zero Dependencies" src="https://img.shields.io/badge/pip%20installs-0-2DD4BF?style=for-the-badge&labelColor=0D0D12" />
  <img alt="Hybrid RAG" src="https://img.shields.io/badge/Search-FTS5%20BM25%20%2B%20RRF-FFFFFF?style=for-the-badge&labelColor=0D0D12" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-0D0D12?style=for-the-badge&labelColor=0D0D12" />
</p>

---

## 🇺🇸 Overview / 🇧🇷 Visão Geral

**local-rag-studio** is a complete, **zero-dependency Hybrid RAG Engine & Noir Web Studio** written in pure Python 3 standard library + SQLite.  
Drop in Markdown, docs, or codebases and chat with them using **Ollama local, OpenAI, Gemini, OpenRouter, or 100% Offline Extractive Mode** — with exact line-number citations (`file.md#L12-L24`) and transparent **BM25 + Vector Cosine + RRF** retrieval scores.

> 🇧🇷 **Estúdio RAG Híbrido 100% Local em 1 comando (zero Docker, zero `pip install`)** — envie seus documentos ou código por arrastar-e-soltar, faça buscas híbridas (SQLite FTS5 BM25 + Vetor TF-IDF + Reciprocal Rank Fusion) e converse com citações exatas de linha via **Ollama local, OpenAI, Gemini, OpenRouter ou modo Offline sem chave de API**.

---

## ✨ Key Features
- **True Hybrid Retrieval (RRF):** Combines **SQLite FTS5 BM25** (exact symbols, error codes, keywords) with **TF-IDF Cosine Similarity** via **Reciprocal Rank Fusion**.
- **Line-Accurate Citations:** Chunker tracks exact `start_line` and `end_line` with overlap so every retrieved passage cites `filename#Lstart-Lend`.
- **Zero-Key Offline Mode Built-In:** Works immediately out-of-the-box with grounded extractive citations — or switch to **Ollama (`localhost:11434`), OpenAI, Gemini, or OpenRouter** in the top bar.
- **Noir Web Studio + Clean REST API:** Drag-and-drop ingestion, document management, and live JSON API (`/api/docs`, `/api/query`, `/api/chat`, `/api/stats`).

---

## 🚀 Quick Start (1 Command!)

```bash
git clone https://github.com/Caddinsk/local-rag-studio.git
cd local-rag-studio

# Start with bundled sample docs ready to query immediately:
python app.py --ingest samples/
```

Open **http://127.0.0.1:8765** in your browser.

### REST API Examples
```bash
# Hybrid Search (returns BM25 rank, Vector cosine score, and RRF score)
curl -X POST http://127.0.0.1:8765/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Reciprocal Rank Fusion","top_k":3}'

# Grounded RAG Chat
curl -X POST http://127.0.0.1:8765/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"How does Ollama connect?","provider":"extractive"}'
```

## 🧪 Tests
```bash
python -m unittest discover -s tests -v
```

## License
MIT — Copyright (c) 2026 Caddinsk.
