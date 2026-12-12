# Hybrid RAG Architecture

`local-rag-studio` combines two complementary retrieval strategies inside a single SQLite database with zero external dependencies:

## 1. Sparse Keyword Search (SQLite FTS5 BM25)
SQLite's built-in FTS5 virtual tables provide fast inverted-index full-text search with BM25 relevance scoring. This excels at exact identifiers, error codes, function names, and technical acronyms.

## 2. Dense-Style Vector Scoring (TF-IDF Cosine Similarity)
Each chunk is vectorized using smoothed log-scaled TF-IDF weights and compared against the query vector via cosine similarity. This boosts passages with high conceptual term overlap even when exact phrasing differs.

## 3. Reciprocal Rank Fusion (RRF)
Both ranked lists are merged via Reciprocal Rank Fusion: `RRF(d) = 1/(60 + rank_bm25) + 1/(60 + rank_vector)`.
Every returned passage carries its exact `filename#Lstart-Lend` line citation.
