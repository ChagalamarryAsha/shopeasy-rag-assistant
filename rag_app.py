"""
rag_app.py  -  ShopEasy RAG Support Assistant (a one-week AI learning project)
=============================================================================

Everything runs FREE on your own computer. No cloud account needed.

DAY 1: RAG pipeline (keyword search with TF-IDF)                    [done]
DAY 2: LLM - a real LLM writes the answers (Ollama)                 [done]
DAY 3: Vector database - embeddings + PostgreSQL/pgvector (Docker)  <-- you are here
DAY 4: Evaluation - measure how good the answers are
DAY 5: Production touches - API, Docker, config, logging

What RAG does (each step is a function below):
  1. INGEST    - load documents from the ./data folder
  2. CHUNK     - cut documents into small pieces
  3. INDEX     - turn every chunk into an EMBEDDING (a list of numbers that captures
                 its meaning) and store it in PostgreSQL with pgvector
  4. RETRIEVE  - embed the question, ask the database for the closest chunks
  5. AUGMENT   - build the messages: rules + retrieved chunks + question
  6. GENERATE  - the LLM writes the answer, citing its sources

Before running (once):
  docker compose up -d                 -> start PostgreSQL + pgvector
  ollama pull llama3.2                 -> the LLM (from Day 2)
  ollama pull nomic-embed-text         -> the embedding model (new today)
  pip install -r requirements.txt

Run:
  python rag_app.py          -> sync the index, then ask questions
  python rag_app.py reset    -> delete everything in the database and start fresh

In the app:
  How long do I have to return a laptop?           -> vector search + LLM (RAG)
  keyword: How long do I have to return a laptop?  -> Day 1 keyword search, to compare
  norag: How long do I have to return a laptop?    -> LLM alone, no documents
"""

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import psycopg
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"

CHUNK_SIZE = 40      # words per chunk
CHUNK_OVERLAP = 10   # words shared between neighbouring chunks (so we don't cut ideas in half)
TOP_K = 3            # how many chunks to retrieve per question
SHOW_PROMPT = False  # set True to print the full messages sent to the LLM

# --- LLM settings (Day 2) ---
# Ollama speaks the same API format as OpenAI, Azure OpenAI and many others.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
TEMPERATURE = 0.1

# --- Embedding + vector database settings (Day 3) ---
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
# nomic-embed-text works best when told whether text is a question or a document.
# If you switch to another embedding model, set both prefixes to "".
QUERY_PREFIX = "search_query: "
DOC_PREFIX = "search_document: "
# Vector search ALWAYS returns the closest chunks - even for "what's the weather?".
# Chunks less similar than this are ignored. Watch the scores and tune it.
MIN_SIMILARITY = 0.5
# Address of the database started by docker-compose.yml (user:password@host:port/database).
# These are local practice credentials only - never put real passwords in code.
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:ragpass@localhost:5432/ragdb")

# ----------------------------------------------------------------------------
# Sample "company documents" for a fictional online shop called ShopEasy.
# In a real company these would be policies, manuals, wiki pages, tickets...
# The program writes them into ./data the first time it runs.
# ----------------------------------------------------------------------------
SAMPLE_DOCS = {
    "return_policy.txt": """ShopEasy Return Policy.
Customers can return most items within 30 days of delivery for a full refund.
Items must be unused and in the original packaging. Electronics can be returned within 15 days only.
Refunds go back to the original payment method within 5 to 7 business days after we receive the item.
Clearance items and gift cards cannot be returned.
To start a return, go to My Orders, choose the item and click Return Item. A free return label is emailed to you.""",

    "shipping.txt": """ShopEasy Shipping Information.
Standard shipping takes 3 to 5 business days and is free on orders over 50 dollars.
Orders under 50 dollars pay a flat shipping fee of 5.99 dollars.
Express shipping takes 1 to 2 business days and costs 14.99 dollars.
We ship to the United States and Canada. International shipping to other countries is not available yet.
You receive a tracking number by email as soon as your order leaves our warehouse.""",

    "warranty.txt": """ShopEasy Warranty.
All electronics sold by ShopEasy include a 1 year manufacturer warranty.
The warranty covers defects in materials and workmanship. It does not cover accidental damage, water damage or normal wear.
Customers can buy ShopEasy Protect, an extended 2 year plan that also covers accidental damage, for 49 dollars.
To make a warranty claim, contact support with your order number and photos of the problem.""",

    "payments.txt": """ShopEasy Payment Options.
We accept Visa, Mastercard, American Express, PayPal and Apple Pay.
Buy now pay later is available through Klarna for orders between 100 and 1000 dollars, split into 4 payments.
Your card is charged when the order ships, not when you place it.
If a payment fails, the order is held for 48 hours so you can update your payment details.""",

    "account_help.txt": """ShopEasy Account Help.
To reset your password, click Forgot Password on the login page and follow the link sent to your email. The link expires after 1 hour.
You can change your delivery address in Account Settings under Addresses.
To delete your account, contact support. Deleting an account removes your order history permanently.
Customer support is open Monday to Friday, 9 am to 6 pm Eastern Time, by chat or at support@shopeasy.example.""",
}


def create_sample_data():
    """Write the sample documents to ./data if the folder is empty."""
    DATA_DIR.mkdir(exist_ok=True)
    if any(DATA_DIR.glob("*.txt")):
        return
    for name, text in SAMPLE_DOCS.items():
        (DATA_DIR / name).write_text(text, encoding="utf-8")
    print(f"Created {len(SAMPLE_DOCS)} sample documents in {DATA_DIR}")


# ----------------------------------------------------------------------------
# STEP 1: INGEST  (the data engineering "Extract" step)
# Day 5 idea: read from object storage (a local stand-in for AWS S3) instead.
# ----------------------------------------------------------------------------
def load_local_documents():
    """Read every .txt file in ./data. Returns a list of {"source", "text"}."""
    docs = []
    for path in sorted(DATA_DIR.glob("*.txt")):
        docs.append({"source": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


# ----------------------------------------------------------------------------
# STEP 2: CHUNK  (the "Transform" step)
# ----------------------------------------------------------------------------
def chunk_documents(docs):
    """Split each document into overlapping chunks of CHUNK_SIZE words.
    Every chunk remembers which document it came from (metadata)."""
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for doc in docs:
        words = doc["text"].split()
        for start in range(0, len(words), step):
            piece = words[start:start + CHUNK_SIZE]
            chunks.append({"source": doc["source"], "text": " ".join(piece)})
            if start + CHUNK_SIZE >= len(words):
                break
    return chunks


# ----------------------------------------------------------------------------
# Talking to Ollama over HTTP (used for both the LLM and the embedding model)
# ----------------------------------------------------------------------------
def post_json(path, payload):
    """POST JSON to the Ollama/OpenAI-style API and return the JSON reply.
    Uses only Python's built-in urllib, so there is nothing extra to install."""
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:  # cloud providers need a key; local Ollama does not
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    request = urllib.request.Request(
        f"{LLM_BASE_URL}{path}", data=json.dumps(payload).encode("utf-8"), headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")
        if error.code == 404:
            model = payload.get("model")
            raise SystemExit(f"Model '{model}' not found. Download it first:  ollama pull {model}\n{detail}")
        raise SystemExit(f"Ollama returned an error ({error.code}): {detail}")
    except urllib.error.URLError:
        raise SystemExit(
            f"Can't reach Ollama at {LLM_BASE_URL}.\n"
            "Is Ollama running? Open the Ollama app (or run 'ollama serve' in another terminal)."
        )


# ----------------------------------------------------------------------------
# EMBEDDINGS (Day 3)
# An embedding model turns text into a long list of numbers (a "vector").
# Texts with similar MEANING get similar numbers - so "laptop" lands close
# to "electronics", even though the words are different.
# ----------------------------------------------------------------------------
def embed_texts(texts):
    """Return one vector (list of floats) per text. Sends them all in one request (a batch)."""
    data = post_json("/embeddings", {"model": EMBED_MODEL, "input": texts})
    return [item["embedding"] for item in sorted(data["data"], key=lambda item: item["index"])]


def to_pgvector(vector):
    """pgvector accepts vectors written as text like '[0.12,-0.5,0.33]'."""
    return "[" + ",".join(str(x) for x in vector) + "]"


# ----------------------------------------------------------------------------
# STEP 3: INDEX  (the "Load" step) - PostgreSQL + pgvector
# ----------------------------------------------------------------------------
def connect_db():
    try:
        return psycopg.connect(DATABASE_URL, autocommit=True)
    except psycopg.OperationalError as error:
        raise SystemExit(
            f"Can't connect to PostgreSQL at {DATABASE_URL}\n"
            "Is the database running? In this folder run:  docker compose up -d\n"
            f"Details: {error}"
        )


def reset_db(conn):
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("DROP TABLE IF EXISTS documents")


def setup_db(conn, dimensions):
    """Create the tables (if they don't exist yet).
    documents = one row per file  (lets us skip files that haven't changed)
    chunks    = one row per chunk, with its embedding in a vector column"""
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.errors.FeatureNotSupported:
        raise SystemExit(
            "This PostgreSQL doesn't have pgvector installed.\n"
            "Use the database from docker-compose.yml (image pgvector/pgvector):  docker compose up -d\n"
            "If you also have another PostgreSQL installed, it may be using port 5432 - see the Day 3 notes."
        )

    # If the embedding model changed, old vectors are useless (different "language"
    # and maybe a different length), so we rebuild from scratch.
    table_exists = conn.execute("SELECT to_regclass('documents') IS NOT NULL").fetchone()[0]
    if table_exists:
        old_models = {row[0] for row in conn.execute("SELECT DISTINCT embed_model FROM documents")}
        if old_models - {EMBED_MODEL}:
            print(f"Embedding model changed {old_models} -> {EMBED_MODEL}: rebuilding the index.")
            reset_db(conn)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            source      TEXT PRIMARY KEY,
            file_hash   TEXT NOT NULL,
            embed_model TEXT NOT NULL,
            indexed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )""")
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id          BIGSERIAL PRIMARY KEY,
            source      TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
            chunk_index INT  NOT NULL,
            content     TEXT NOT NULL,
            embedding   VECTOR({dimensions}) NOT NULL
        )""")
    # HNSW = an index that finds nearest vectors fast without comparing every row.
    # vector_cosine_ops = measure closeness with cosine distance.
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")


def file_hash(text):
    """A fingerprint of the file's content. If the fingerprint is the same, the file hasn't changed."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sync_index(conn, docs):
    """INCREMENTAL LOAD - a core data engineering pattern:
    only embed files that are new or changed, and delete files that are gone.
    Running it twice in a row does nothing the second time (it is 'idempotent')."""
    indexed = dict(conn.execute("SELECT source, file_hash FROM documents").fetchall())
    counts = {"new": 0, "updated": 0, "unchanged": 0, "removed": 0}

    for doc in docs:
        new_hash = file_hash(doc["text"])
        old_hash = indexed.get(doc["source"])
        if old_hash == new_hash:
            counts["unchanged"] += 1
            continue

        chunks = chunk_documents([doc])
        vectors = embed_texts([DOC_PREFIX + c["text"] for c in chunks])
        with conn.transaction():  # all-or-nothing: never leave a half-loaded file
            conn.execute("DELETE FROM documents WHERE source = %s", (doc["source"],))  # also deletes its chunks
            conn.execute(
                "INSERT INTO documents (source, file_hash, embed_model) VALUES (%s, %s, %s)",
                (doc["source"], new_hash, EMBED_MODEL),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (source, chunk_index, content, embedding) VALUES (%s, %s, %s, %s::vector)",
                    [(doc["source"], i, c["text"], to_pgvector(v)) for i, (c, v) in enumerate(zip(chunks, vectors))],
                )
        counts["updated" if old_hash else "new"] += 1

    current_sources = {d["source"] for d in docs}
    for source in indexed:
        if source not in current_sources:
            conn.execute("DELETE FROM documents WHERE source = %s", (source,))
            counts["removed"] += 1

    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"Index sync: {counts['new']} new, {counts['updated']} updated, "
          f"{counts['unchanged']} unchanged, {counts['removed']} removed -> {total} chunks in PostgreSQL")


# ----------------------------------------------------------------------------
# STEP 4: RETRIEVE
# ----------------------------------------------------------------------------
def retrieve_vector(conn, question, top_k=TOP_K):
    """Semantic search: embed the question, then let PostgreSQL find the nearest chunks.
    <=> is pgvector's cosine DISTANCE operator (0 = same meaning). Similarity = 1 - distance."""
    query_vector = to_pgvector(embed_texts([QUERY_PREFIX + question])[0])
    rows = conn.execute(
        """
        SELECT source, content, 1 - (embedding <=> %s::vector) AS similarity
        FROM chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (query_vector, query_vector, top_k),
    ).fetchall()
    return [{"source": s, "text": t, "score": float(score)} for s, t, score in rows]


def build_keyword_index(docs):
    """Day 1's TF-IDF keyword search, kept so you can compare it with vector search."""
    chunks = chunk_documents(docs)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return chunks, vectorizer, matrix


def retrieve_keyword(question, keyword_index, top_k=TOP_K):
    chunks, vectorizer, matrix = keyword_index
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    best = scores.argsort()[::-1][:top_k]
    return [{**chunks[i], "score": float(scores[i])} for i in best if scores[i] > 0]


def print_chunks(title, retrieved, threshold=None):
    print(f"\n--- {title} ---")
    if not retrieved:
        print("  (nothing found)")
    for c in retrieved:
        note = "   <- below MIN_SIMILARITY, ignored" if threshold is not None and c["score"] < threshold else ""
        print(f"  score={c['score']:.2f}  {c['source']}: {c['text'][:70]}...{note}")


# ----------------------------------------------------------------------------
# STEP 5: AUGMENT
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful ShopEasy customer support assistant.\n"
    "Rules:\n"
    "1. Answer using ONLY the information in the CONTEXT. Do not use outside knowledge.\n"
    "2. If the CONTEXT does not contain the answer, say: \"I don't know based on our documents.\"\n"
    "3. After each fact, cite the source number in square brackets, like [1].\n"
    "4. Keep answers short: 1 to 3 sentences."
)


def build_messages(question, retrieved):
    """Combine the rules + retrieved context + question into chat messages."""
    context = "\n\n".join(f"[{i + 1}] (from {c['source']})\n{c['text']}" for i, c in enumerate(retrieved))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]


# ----------------------------------------------------------------------------
# STEP 6: GENERATE
# ----------------------------------------------------------------------------
def call_llm(messages, temperature=TEMPERATURE):
    """Send chat messages to the LLM. Returns (answer, token usage, seconds)."""
    start = time.time()
    data = post_json("/chat/completions", {"model": LLM_MODEL, "messages": messages, "temperature": temperature})
    answer = data["choices"][0]["message"]["content"].strip()
    return answer, data.get("usage", {}), time.time() - start


def generate(question, retrieved):
    if not retrieved:
        # Nothing relevant found -> don't even call the LLM (saves time and money)
        return "I don't know based on our documents.", {}, 0.0
    return call_llm(build_messages(question, retrieved))


def print_stats(usage, seconds):
    if usage:
        print(f"   [{LLM_MODEL} | {usage.get('prompt_tokens', '?')} tokens in, "
              f"{usage.get('completion_tokens', '?')} tokens out | {seconds:.1f} s]")


# ----------------------------------------------------------------------------
# Main program
# ----------------------------------------------------------------------------
def main():
    conn = connect_db()

    if len(sys.argv) > 1 and sys.argv[1] == "reset":
        reset_db(conn)
        print("Database tables deleted. Run 'python rag_app.py' to rebuild the index.")
        return

    create_sample_data()
    docs = load_local_documents()

    dimensions = len(embed_texts(["dimension check"])[0])
    print(f"Embedding model: {EMBED_MODEL} ({dimensions} numbers per vector)")
    setup_db(conn, dimensions)
    sync_index(conn, docs)
    keyword_index = build_keyword_index(docs)

    print(f"LLM: {LLM_MODEL}")
    print("Ask a question about ShopEasy (or type 'quit').")
    print("Try:  How long do I have to return a laptop?")
    print("Then: keyword: How long do I have to return a laptop?\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        if question.lower().startswith("norag:"):
            answer, usage, seconds = call_llm([{"role": "user", "content": question[6:].strip()}])
            print(f"\nLLM WITHOUT RAG (no documents):\n{answer}")
            print_stats(usage, seconds)
            print()
            continue

        if question.lower().startswith("keyword:"):
            print_chunks("Day 1 KEYWORD search (TF-IDF)", retrieve_keyword(question[8:].strip(), keyword_index))
            print_chunks("Day 3 VECTOR search (embeddings)", retrieve_vector(conn, question[8:].strip()), MIN_SIMILARITY)
            print()
            continue

        retrieved = retrieve_vector(conn, question)
        print_chunks("STEP 4: Retrieved chunks (vector search)", retrieved, MIN_SIMILARITY)
        relevant = [c for c in retrieved if c["score"] >= MIN_SIMILARITY]

        if SHOW_PROMPT and relevant:
            print("\n--- STEP 5: Messages sent to the LLM ---")
            for m in build_messages(question, relevant):
                print(f"[{m['role'].upper()}]\n{m['content']}\n")

        print("\n--- STEP 6: Answer ---")
        answer, usage, seconds = generate(question, relevant)
        print(answer)
        print_stats(usage, seconds)
        print()

    conn.close()


if __name__ == "__main__":
    main()
