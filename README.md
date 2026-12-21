##Live demo
https://lecture-notes-app-bot-bmat9lrb46kpcymranb4gh.streamlit.app/
# Lecture Notes RAG Bot (From Scratch)
A lightweight Retrieval-Augmented Generation (RAG) web app built from scratch using NumPy and the Gemini API—without LangChain or vector-DB wrappers.

## How It Works
1. **PDF Ingestion & Chunking:** Splits uploaded PDFs into overlapping 800-character chunks tagged with `[Page X]` metadata.
2. **Semantic Embeddings:** Converts chunks and queries into vectors using `gemini-embedding-001`.
3. **Vector Search (From Scratch):** Ranks chunks via NumPy cosine similarity and passes the top 4 excerpts + document metadata to `gemini-3.5-flash-lite`.
4. **Explainable UI:** Built with Streamlit, featuring chat memory, answer style controls, and an expandable similarity-score inspector.

## Run Locally
```bash
git clone [https://github.com/bharadwaj-iitp/lecture-notes-qa-bot.git](https://github.com/bharadwaj-iitp/lecture-notes-qa-bot.git)
cd lecture-notes-qa-bot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Retrieval Evaluation (`eval.py`)
Tested against [*Attention Is All You Need*](https://arxiv.org/pdf/1706.03762) (15 pages, `n=5` direct technical queries, `top_k=4`, `chunk_size=800`, `overlap=100`):
- **Hit Rate@4:** 100.00% (5/5)
- **MRR:** 1.000 (every expected page ranked #1)
