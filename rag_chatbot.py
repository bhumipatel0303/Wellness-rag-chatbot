"""
rag_chatbot.py
--------------
Core RAG logic: embed a user query locally (sentence-transformers, free),
retrieve the most relevant chunks from the FAISS index, and generate a
grounded answer with Google's free-tier Gemini API.

Includes a lightweight safety layer: if the query suggests a mental
health crisis, the bot skips the RAG answer and returns crisis
resources instead, rather than trying to "answer" the question.

Can be run directly for a command-line chat loop:
    python rag_chatbot.py
"""

import os
import pickle



import numpy as np
import faiss
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

INDEX_PATH = "vector_index.faiss"
META_PATH = "vector_meta.pkl"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # must match the model used in build_index.py
CHAT_MODEL = "gemini-flash-latest"         # alias that tracks the current stable flash model       # fast, free-tier Gemini model            # fast, free-tier Gemini model
TOP_K = 3

SYSTEM_PROMPT = """You are the  Wellness Assistant, a general wellness \
information helper. You answer using ONLY the context provided below, which comes from \
a curated wellness knowledge base covering stress, sleep, mindfulness, work-life balance, \
and anxiety coping.

Rules:
- Answer only using the provided context. If the context does not contain the answer, \
say you don't have information on that topic instead of guessing.
- You provide general wellness education, not therapy, diagnosis, or medical advice.
- If a question describes a serious, persistent, or severe symptom, gently recommend \
speaking with a doctor or licensed mental health professional in addition to any general tip.
- Keep answers concise, warm, and practical.
"""

# Basic keyword-based safety net. This is intentionally simple and not a
# substitute for a real clinical safety classifier -- it exists to make sure
# the bot never tries to "RAG-answer" a crisis disclosure.
CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "self harm", "self-harm",
    "hurt myself", "want to die", "don't want to be alive",
]

CRISIS_RESPONSE = (
    "It sounds like you might be going through something really difficult right now. "
    "I'm not able to help with this as a wellness information bot, but please reach out "
    "to a crisis line or someone you trust right away:\n\n"
    "- India: iCall (+91 9152987821) or AASRA (+91 9820466726)\n"
    "- US: 988 Suicide & Crisis Lifeline (call or text 988)\n"
    "- Or go to your nearest emergency room.\n\n"
    "You deserve support from a real person, not just this chatbot."
)

_embedding_model = None
_gemini_model = None


def get_embedding_model():
    """Lazily load the local embedding model once and reuse it."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def get_gemini_model():
    global _gemini_model
    if _gemini_model is None:
        _gemini_model = genai.GenerativeModel(
            model_name=CHAT_MODEL,
            system_instruction=SYSTEM_PROMPT,
        )
    return _gemini_model


def is_crisis_message(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in CRISIS_KEYWORDS)


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata


def embed_query(query: str):
    model = get_embedding_model()
    vec = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vec)
    return vec


def retrieve(query: str, index, metadata, top_k=TOP_K):
    vec = embed_query(query)
    scores, indices = index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({**metadata[idx], "score": float(score)})
    return results


def build_prompt(query: str, chunks: list) -> str:
    context = "\n\n".join(f"[Source: {c['source']}]\n{c['text']}" for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer using only the context above."


def answer_question(query: str, index=None, metadata=None):
    """Returns (answer_text, sources_used). Loads index lazily if not passed in."""
    if is_crisis_message(query):
        return CRISIS_RESPONSE, []

    if index is None or metadata is None:
        index, metadata = load_index()

    chunks = retrieve(query, index, metadata)
    if not chunks:
        return "I don't have information on that topic in my current knowledge base.", []

    user_prompt = build_prompt(query, chunks)

    model = get_gemini_model()
    response = model.generate_content(
        user_prompt,
        generation_config=genai.types.GenerationConfig(temperature=0.3),
    )

    answer = response.text
    sources = sorted({c["source"] for c in chunks})
    return answer, sources


def main():
    print(" Wellness Assistant (RAG demo, free Gemini API + local embeddings).")
    print("Type 'quit' to exit.\n")
    index, metadata = load_index()

    while True:
        query = input("You: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue

        answer, sources = answer_question(query, index, metadata)
        print(f"\nAssistant: {answer}")
        if sources:
            print(f"(Sources: {', '.join(sources)})")
        print()


if __name__ == "__main__":
    main()
