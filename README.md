# ShopEasy RAG Support Assistant

A customer-support assistant that answers questions from a company's own policy documents using **RAG (Retrieval-Augmented Generation)**.
I'm building it step by step, one AI concept per day, and everything runs free on a laptop.

## What it does

Ask *"Do you ship to Germany?"* and the app:

1. **Ingests** the company documents (`data/*.txt`)
2. **Chunks** them into small overlapping pieces, keeping the source file as metadata
3. **Indexes** the chunks so they can be searched
4. **Retrieves** the chunks most relevant to the question
5. **Augments** a prompt with those chunks and the question
6. **Generates** an answer with sources (an LLM is added on Day 2)

```mermaid
flowchart LR
    A[Documents] --> B[Chunk] --> C[Index]
    Q[User question] --> D[Retrieve top-k chunks]
    C --> D --> E[Build prompt] --> F[LLM answer + sources]
```

## Why this is a data engineering project

| RAG step | Data engineering equivalent |
|---|---|
| Ingest | Extract |
| Chunk and add metadata | Transform |
| Index | Load into a searchable store |
| Retrieve and generate | Serving layer |

## Progress

- [x] **Day 1:** RAG pipeline with keyword search (TF-IDF, scikit-learn)
- [ ] **Day 2:** LLM generation with a local model (Ollama)
- [ ] **Day 3:** Semantic search with embeddings and a vector database (PostgreSQL + pgvector in Docker)
- [ ] **Day 4:** Evaluation (retrieval and answer-quality metrics)
- [ ] **Day 5:** Production touches (API, Docker, config, logging)

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python rag_app.py
```

Try asking: `How long do I have to return a laptop?`

## What I learned

- **Day 1:** Keyword search can't tell that a "laptop" is an "electronic," so it missed the 15-day electronics rule. Semantic (embedding) search fixes this on Day 3.

## Tech

Python · scikit-learn · *(coming: Ollama · PostgreSQL/pgvector · Docker · FastAPI)*
