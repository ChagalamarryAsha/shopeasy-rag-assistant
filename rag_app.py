"""
rag_app.py  -  ShopEasy RAG Support Assistant (a one-week AI learning project)
=============================================================================

Everything runs FREE on your own computer. No cloud account needed.

DAY 1: RAG pipeline (keyword search with TF-IDF)          <-- you are here
DAY 2: LLM  - plug a real LLM into generate()  (Ollama, a free local LLM)
DAY 3: Vector database - embeddings + PostgreSQL/pgvector  (runs in Docker)
DAY 4: Evaluation - measure how good the answers are
DAY 5: Production touches - API, Docker, config, logging

What RAG does, in 6 steps (each step is one function below):
  1. INGEST    - load documents from the ./data folder
  2. CHUNK     - cut documents into small pieces
  3. INDEX     - turn every chunk into numbers so we can search it
  4. RETRIEVE  - find the chunks most relevant to the user's question
  5. AUGMENT   - build a prompt: instructions + retrieved chunks + question
  6. GENERATE  - an LLM writes the answer (Day 1: placeholder, Day 2: real LLM)

How to run:
  python rag_app.py
"""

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
# ----------------------------------------------------------------------------
def build_prompt(question, retrieved):
    """Combine instructions + retrieved context + question into one prompt.
    This exact text is what we will send to the LLM on Day 2."""
    context = "\n\n".join(f"[{i + 1}] (from {c['source']})\n{c['text']}" for i, c in enumerate(retrieved))
    return (
        "You are a helpful ShopEasy support assistant.\n"
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n"
        "Mention the source number, like [1], for each fact you use.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )


# ----------------------------------------------------------------------------
# STEP 6: GENERATE
# Day 1: no LLM yet - we just return the best matching chunk.
# Day 2: we replace the body of this function with a call to a local LLM (Ollama).
# ----------------------------------------------------------------------------
def generate(prompt, retrieved):
    if not retrieved:
        return "Sorry, I couldn't find anything about that in the documents."
    best = retrieved[0]
    return f"(Day 1 - no LLM yet) Best matching passage from {best['source']}:\n  {best['text']}"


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
    print("Try: How long do I have to return a laptop?\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        retrieved = retrieve(question, chunks, vectorizer, matrix)

        print("\n--- STEP 4: Retrieved chunks ---")
        for c in retrieved:
            print(f"  score={c['score']:.2f}  {c['source']}: {c['text'][:80]}...")

        prompt = build_prompt(question, retrieved)
        print("\n--- STEP 5: Prompt that will go to the LLM (Day 2) ---")
        print(prompt)

        print("\n--- STEP 6: Answer ---")
        print(generate(prompt, retrieved))
        print()


if __name__ == "__main__":
    main()
