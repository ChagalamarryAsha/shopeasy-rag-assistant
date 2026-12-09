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
6. **Generates** a short answer with an LLM running locally (Ollama), citing its sources like [1]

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
- [x] **Day 2:** LLM generation with a local model (Ollama, OpenAI-compatible chat API)
- [ ] **Day 3:** Semantic search with embeddings and a vector database (PostgreSQL + pgvector in Docker)
- [ ] **Day 4:** Evaluation (retrieval and answer-quality metrics)
- [ ] **Day 5:** Production touches (API, Docker, config, logging)

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Install Ollama from ollama.com, then download a model once:
ollama pull llama3.2

python rag_app.py
```

Try asking: `How long do I have to return a laptop?`
Then compare with the LLM alone: `norag: How long do I have to return a laptop?`

## What I learned

- **Day 1:** Keyword search can't tell that a "laptop" is an "electronic," so it missed the 15-day electronics rule. Semantic (embedding) search fixes this on Day 3.
- **Day 2:** Without RAG, the LLM confidently invents a return policy (a hallucination). With RAG, it answers from our documents and cites them. *(Replace with what you saw.)*
- **Day 2:** Integrated Llama 3.2 using Ollama and an OpenAI-compatible API. Without RAG, the LLM provided general laptop return policies. With RAG, it correctly identified ShopEasy's 15-day electronics return policy and cited the supporting source. Observed the differences in token usage, response time, and answer relevance.

## Tech

Python · scikit-learn · Ollama (Llama 3.2) · *(coming: PostgreSQL/pgvector · Docker · FastAPI)*
