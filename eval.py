import os
import re
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def chunk_pdf(pdf_path, chunk_size=800, overlap=100):
    """Split PDF pages into overlapping chunks tagged with [Page X]."""
    reader = PdfReader(pdf_path)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), chunk_size - overlap):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(f"[Page {page_num}] {piece}")
    return chunks


def embed_batch(texts, batch_size=20):
    """Embed texts in batches to reduce API calls."""
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = client.models.embed_content(model="gemini-embedding-001", contents=batch)
        all_vectors.extend(np.array(e.values) for e in res.embeddings)
    return all_vectors


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def extract_page(chunk):
    """Read the page number from the '[Page X]' prefix."""
    match = re.search(r"\[Page (\d+)\]", chunk)
    return int(match.group(1)) if match else None


def evaluate(pdf_path, test_set, top_k=4):
    print(f"Indexing {pdf_path}...")
    chunks = chunk_pdf(pdf_path)[:200]
    chunk_vecs = embed_batch(chunks)

    questions = [q for q, _ in test_set]
    q_vecs = embed_batch(questions)

    hits = 0
    reciprocal_ranks = []

    print("\n--- Results ---")
    for (question, expected_page), q_vec in zip(test_set, q_vecs):
        scored = [
            (cosine_similarity(q_vec, c_vec), chunk)
            for c_vec, chunk in zip(chunk_vecs, chunks)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        top_pages = [extract_page(chunk) for _, chunk in scored[:top_k]]

        if expected_page in top_pages:
            hits += 1
            rank = top_pages.index(expected_page) + 1
            reciprocal_ranks.append(1.0 / rank)
            status = f"HIT (rank #{rank})"
        else:
            reciprocal_ranks.append(0.0)
            status = f"MISS (expected p.{expected_page}, got {top_pages})"

        print(f"Q: {question}\n   -> {status}\n")

    hit_rate = hits / len(test_set)
    mrr = sum(reciprocal_ranks) / len(test_set)
    print(f"Summary (Top-{top_k}): Hit Rate = {hit_rate:.2%} | MRR = {mrr:.3f}")


if __name__ == "__main__":
    # Replace these with 5-10 REAL questions and the exact page number in your sample.pdf
    TEST_SET = [
        ("How many identical layers are in the encoder stack?", 3),
        ("What is the formula for Scaled Dot-Product Attention?", 4),
        ("How many parallel attention heads (h) does the Transformer use?", 5),
        ("How does the position-wise feed-forward network work?", 5),
        ("What training data and batching setup did the authors use?", 7),
    ]
    evaluate("sample.pdf", TEST_SET, top_k=4)