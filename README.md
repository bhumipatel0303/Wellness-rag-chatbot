<img width="1843" height="962" alt="Screenshot 2026-07-31 125202" src="https://github.com/user-attachments/assets/d24e09ab-037c-4254-baa7-d41f39b98503" />
# Wellness Assistant — RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers everyday wellness
questions (stress management, sleep, mindfulness, work-life balance, anxiety
coping) using a curated knowledge base, grounded responses, and a basic
safety layer for crisis-related messages.

## Why this project

Built as a practical, real-world application of LLMs + RAG: instead of
letting a language model answer from general training data (which can be
inaccurate or ungrounded), this bot retrieves relevant passages from a
trusted knowledge base first, then asks the LLM to answer *only* from that
retrieved context. This is the same pattern used in production RAG systems
for customer support, internal knowledge bases, and document Q&A.

This version uses a **completely free stack**:
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`) — runs locally
  on your machine, no API key, no cost.
- **Generation**: [Google Gemini API](https://aistudio.google.com/apikey) —
  free tier, no credit card required, just a Google account.

## Architecture

```
User question
     │
     ▼
Embed query locally (sentence-transformers, free, no API call)
     │
     ▼
Search FAISS vector index  ──►  top-k relevant chunks from knowledge_base/*.txt
     │
     ▼
Build prompt: system instructions + retrieved context + question
     │
     ▼
Gemini chat completion (gemini-1.5-flash, free tier)  ──►  grounded answer + cited sources
```

A lightweight keyword-based safety check runs before retrieval: if a message
suggests a mental health crisis, the bot skips the RAG pipeline entirely and
returns crisis helpline information instead of attempting to "answer" it.

## Project structure

```
wellness-rag-chatbot/
├── knowledge_base/          # Source wellness documents (plain text)
│   ├── stress_management.txt
│   ├── sleep_hygiene.txt
│   ├── mindfulness_practices.txt
│   ├── work_life_balance.txt
│   └── anxiety_coping.txt
├── build_index.py           # Chunks docs + builds the FAISS vector index
├── rag_chatbot.py           # Core retrieval + generation logic (+ CLI chat)
├── app.py                   # Streamlit chat UI
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   (The first install pulls in `sentence-transformers` and its dependencies,
   which can take a few minutes — this is what makes embeddings free/local.)
2. Get a free Gemini API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
   (sign in with a Google account, no credit card needed), then copy
   `.env.example` to `.env` and paste it in:
   ```
   cp .env.example .env
   ```
3. Build the vector index (run once, and again whenever you edit the
   knowledge base). The first run also downloads the small embedding model
   (~90MB) automatically:
   ```
   python build_index.py
   ```
4. Chat via the command line:
   ```
   python rag_chatbot.py
   ```
   Or launch the web UI:
   ```
   streamlit run app.py
   ```

## Example questions to try

- "I've been having trouble falling asleep, what can I do?"
- "How can I manage stress before a big presentation?"
- "What's a simple mindfulness exercise I can try today?"
- "How do I know if I'm burning out at work?"

## Extending this project

Ideas to take this further (good talking points for an internship interview):
- Swap the flat FAISS index for an approximate index (HNSW/IVF) as the
  knowledge base grows.
- Add a re-ranking step after retrieval for better relevance.
- Turn this into an **agent**: give it a tool to look up a user's saved
  preferences, or to escalate to a human when confidence is low.
- Add conversation memory so follow-up questions use prior context.
- Swap Gemini for a fully local LLM too (e.g., via Ollama) to run with zero
  network dependency at all.

## Resume bullet points

- Built an end-to-end RAG chatbot in Python using local sentence-transformer
  embeddings, FAISS vector search, and the Google Gemini API to answer
  wellness questions from a curated knowledge base.
- Designed a retrieval pipeline (chunking, embedding, similarity search) and
  a grounded prompting strategy to reduce hallucination and keep answers
  scoped to trusted source material.
- Implemented a safety layer to detect crisis-related messages and redirect
  users to appropriate professional resources instead of generating a
  model response.
- Built a Streamlit interface for interactive testing and demonstration.

## Disclaimer

This is an educational demo project. It is not a medical device and is not
intended to diagnose, treat, or replace professional mental health care.
