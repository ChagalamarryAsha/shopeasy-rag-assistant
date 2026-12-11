# ShopEasy RAG Support Assistant

A customer-support assistant that answers questions from a company's own policy documents using **RAG (Retrieval-Augmented Generation)**.
I'm building it step by step, one AI concept per day, and everything runs free on a laptop.

## What it does

Ask *"Do you ship to Germany?"* and the app:

1. **Ingests** the company documents (`data/*.txt`)
2. **Chunks** them into small overlapping pieces, keeping the source file as metadata
3. **Indexes** each chunk as an **embedding** (a vector that captures meaning) in **PostgreSQL + pgvector**, loading only new or changed files
4. **Retrieves** the chunks closest in *meaning* to the question (semantic search)
5. **Augments** a prompt with those chunks and the question
6. **Generates** a short answer with an LLM running locally (Ollama), citing its sources like [1]

```mermaid
flowchart LR
    A[Documents] --> B[Chunk] --> C[Embed] --> DB[(PostgreSQL + pgvector)]
    Q[User question] --> QE[Embed question] --> D[Nearest chunks]
    DB --> D --> E[Build prompt] --> F[LLM answer + sources]
```

## Why this is a data engineering project

| RAG step | Data engineering equivalent |
|---|---|
| Ingest | Extract |
| Chunk and add metadata | Transform |
| Index | Load into a database, with **incremental loads**: file hashes mean only new or changed files are re-embedded, and deleted files are removed |
| Retrieve and generate | Serving layer |

## Progress

- [x] **Day 1:** RAG pipeline with keyword search (TF-IDF, scikit-learn)
- [x] **Day 2:** LLM generation with a local model (Ollama, OpenAI-compatible chat API)
- [x] **Day 3:** Semantic search with embeddings (nomic-embed-text) in a vector database (PostgreSQL + pgvector in Docker), with incremental indexing
- [ ] **Day 4:** Evaluation (retrieval and answer-quality metrics)
- [ ] **Day 5:** Production touches (API, Docker, config, logging)

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Start PostgreSQL + pgvector (needs Docker Desktop)
docker compose up -d

# Install Ollama from ollama.com, then download the models once:
ollama pull llama3.2
ollama pull nomic-embed-text

python rag_app.py
```

Try asking: `How long do I have to return a laptop?`
Compare search methods: `keyword: How long do I have to return a laptop?`
Compare with the LLM alone: `norag: How long do I have to return a laptop?`

## What I learned

- **Day 1:** Keyword search can't tell that a "laptop" is an "electronic," so it missed the 15-day electronics rule. Semantic (embedding) search fixes this on Day 3.
- **Day 2:** Integrated Llama 3.2 using Ollama and an OpenAI-compatible API. Without RAG, the LLM provided general laptop return policies. With RAG, it correctly identified ShopEasy's 15-day electronics return policy and cited the supporting source. Observed differences in token usage, response time, and answer relevance.*
- **Day 3:** Implemented semantic search using nomic-embed-text, PostgreSQL, and pgvector with 768-dimensional embeddings.
  - Semantic search ranked the relevant laptop return policy first, compared to second in TF-IDF keyword search.
  - Tested similarity thresholds of 0.5 and 0.6. Increasing the threshold filtered irrelevant questions but excluded useful shipping context, causing the LLM to hallucinate an incorrect answer about Germany. Retained 0.5 based on the observed results.
  - Implemented incremental indexing using SHA-256 file hashes to detect new, modified, unchanged, and deleted documents.
  - Verified that unchanged documents were not re-embedded.
  - Successfully tested document insertion, modification, and deletion.
  - Validated PostgreSQL tables, 768-dimensional embeddings, and 13 chunks across 5 documents using SQL queries.

## Tech

Python · scikit-learn · Ollama (Llama 3.2, nomic-embed-text) · PostgreSQL + pgvector · Docker · *(coming: FastAPI)*
