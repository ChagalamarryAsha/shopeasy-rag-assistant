"""
rag_app.py  -  ShopEasy RAG Support Assistant (a one-week AI learning project)
=============================================================================

Everything runs FREE on your own computer. No cloud account needed.

DAY 1: RAG pipeline (keyword search with TF-IDF)          [done]
DAY 2: LLM  - a real LLM writes the answers (Ollama)       <-- you are here
DAY 3: Vector database - embeddings + PostgreSQL/pgvector  (runs in Docker)
DAY 4: Evaluation - measure how good the answers are
DAY 5: Production touches - API, Docker, config, logging

What RAG does, in 6 steps (each step is one function below):
  1. INGEST    - load documents from the ./data folder
  2. CHUNK     - cut documents into small pieces
  3. INDEX     - turn every chunk into numbers so we can search it
  4. RETRIEVE  - find the chunks most relevant to the user's question
  5. AUGMENT   - build a prompt: instructions + retrieved chunks + question
  6. GENERATE  - an LLM writes the answer, citing its sources

How to run:
  1. Start Ollama (open the Ollama app) and download a model once:  ollama pull llama3.2
  2. python rag_app.py

In the app:
  Do you ship to Germany?           -> RAG answer (LLM + your documents)
  norag: Do you ship to Germany?    -> LLM alone, no documents (watch it guess!)
"""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"

CHUNK_SIZE = 40      # words per chunk
CHUNK_OVERLAP = 10   # words shared between neighbouring chunks (so we don't cut ideas in half)
TOP_K = 3            # how many chunks to retrieve per question
SHOW_PROMPT = True   # print the full prompt sent to the LLM (great for learning)

# --- LLM settings (Day 2) ---
# Ollama runs on your laptop and speaks the same "chat completions" API format
# that OpenAI, Azure OpenAI and many other providers use. To switch provider later,
# change these three settings - the rest of the code stays the same.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")  # Ollama's address
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")                         # which model to use
LLM_API_KEY = os.getenv("LLM_API_KEY", "")                             # Ollama needs no key
TEMPERATURE = 0.1   # 0 = focused and repeatable, 1+ = creative. Support bots want low.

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
# STEP 3: INDEX  (the "Load" step - make the data searchable)
# Day 1 uses TF-IDF: a classic keyword-based way to turn text into numbers.
# Day 3 we replace this with embeddings + a vector database (understands meaning).
# ----------------------------------------------------------------------------
def build_index(chunks):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return vectorizer, matrix


# ----------------------------------------------------------------------------
# STEP 4: RETRIEVE
# ----------------------------------------------------------------------------
def retrieve(question, chunks, vectorizer, matrix, top_k=TOP_K):
    """Score every chunk against the question and return the best ones."""
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, matrix)[0]
    best = scores.argsort()[::-1][:top_k]
    return [{**chunks[i], "score": float(scores[i])} for i in best if scores[i] > 0]


# ----------------------------------------------------------------------------
# STEP 5: AUGMENT
# LLM chat APIs take a list of "messages", each with a role:
#   system - the rules: who the assistant is and how it must behave
#   user   - what the user sends (here: retrieved context + the question)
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
    user_message = f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


# ----------------------------------------------------------------------------
# STEP 6: GENERATE  (Day 2: a real LLM)
# ----------------------------------------------------------------------------
def call_llm(messages, temperature=TEMPERATURE):
    """Send messages to the LLM over HTTP and return (answer, token usage, seconds).
    Uses only Python's built-in urllib, so there is nothing extra to install."""
    body = json.dumps({"model": LLM_MODEL, "messages": messages, "temperature": temperature}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:  # cloud providers need a key; local Ollama does not
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    request = urllib.request.Request(f"{LLM_BASE_URL}/chat/completions", data=body, headers=headers)

    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")
        if error.code == 404:
            raise SystemExit(f"Model '{LLM_MODEL}' not found. Download it first:  ollama pull {LLM_MODEL}\n{detail}")
        raise SystemExit(f"LLM returned an error ({error.code}): {detail}")
    except urllib.error.URLError:
        raise SystemExit(
            f"Can't reach the LLM at {LLM_BASE_URL}.\n"
            "Is Ollama running? Open the Ollama app (or run 'ollama serve' in another terminal)."
        )
    seconds = time.time() - start

    answer = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    return answer, usage, seconds


def generate(question, retrieved):
    """RAG answer: the LLM answers from the retrieved chunks."""
    if not retrieved:
        # Nothing relevant found -> don't even call the LLM (saves time and money)
        return "I don't know based on our documents.", {}, 0.0
    return call_llm(build_messages(question, retrieved))


def generate_without_rag(question):
    """For comparison only: ask the LLM directly, with no documents."""
    return call_llm([{"role": "user", "content": question}])


def print_stats(usage, seconds):
    """Tokens = pieces of words. Cloud LLMs charge per token, so this is your 'cost meter'."""
    if usage:
        print(f"   [{LLM_MODEL} | {usage.get('prompt_tokens', '?')} tokens in, "
              f"{usage.get('completion_tokens', '?')} tokens out | {seconds:.1f} s]")


# ----------------------------------------------------------------------------
# Main program
# ----------------------------------------------------------------------------
def main():
    create_sample_data()
    docs = load_local_documents()

    chunks = chunk_documents(docs)
    vectorizer, matrix = build_index(chunks)
    print(f"\nLoaded {len(docs)} documents -> {len(chunks)} chunks -> index ready.")
    print("Ask a question about ShopEasy (or type 'quit').")
    print(f"LLM: {LLM_MODEL} at {LLM_BASE_URL}")
    print("Try: How long do I have to return a laptop?")
    print("Then: norag: How long do I have to return a laptop?   (LLM without your documents)\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        # Comparison mode: LLM alone, no RAG
        if question.lower().startswith("norag:"):
            plain_question = question[len("norag:"):].strip()
            answer, usage, seconds = generate_without_rag(plain_question)
            print(f"\nLLM WITHOUT RAG (no documents):\n{answer}")
            print_stats(usage, seconds)
            print()
            continue

        retrieved = retrieve(question, chunks, vectorizer, matrix)

        print("\n--- STEP 4: Retrieved chunks ---")
        for c in retrieved:
            print(f"  score={c['score']:.2f}  {c['source']}: {c['text'][:80]}...")

        if SHOW_PROMPT and retrieved:
            print("\n--- STEP 5: Messages sent to the LLM ---")
            for m in build_messages(question, retrieved):
                print(f"[{m['role'].upper()}]\n{m['content']}\n")

        print("--- STEP 6: Answer ---")
        answer, usage, seconds = generate(question, retrieved)
        print(answer)
        print_stats(usage, seconds)
        print()


if __name__ == "__main__":
    main()
