import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

st.title("Lecture Notes RAG Bot (v2.0)")

# Sidebar controls (clean UI, recruiter-friendly)
with st.sidebar:
    st.header("Settings")
    style = st.selectbox(
        "Answer style:",
        ["Concise Bullets", "Detailed Explanation", "Simple Hinglish"],
    )
    top_k = st.slider("Chunks to retrieve (Top-K):", min_value=2, max_value=8, value=4)
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()


def chunk_pdf(uploaded_file, chunk_size=800, overlap=100):
    """Split each PDF page into overlapping text chunks with page tags."""
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), chunk_size - overlap):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(f"[Page {page_num}] {piece}")
    return chunks, len(reader.pages)


def embed_batch(texts, batch_size=20):
    """Embed texts in batches to cut API calls and speed up indexing."""
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = client.models.embed_content(model="gemini-embedding-001", contents=batch)
        all_vectors.extend(np.array(e.values) for e in res.embeddings)
    return all_vectors


def cosine_similarity(a, b):
    """Measure how close two vectors are in meaning (1.0 = identical)."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


uploaded_pdf = st.file_uploader("Upload your lecture PDF", type="pdf")

if "messages" not in st.session_state:
    st.session_state.messages = []

if uploaded_pdf and st.session_state.get("pdf_name") != uploaded_pdf.name:
    with st.spinner("Chunking and batch-indexing full PDF..."):
        chunks, total_pages = chunk_pdf(uploaded_pdf)
        chunks = chunks[:200]  # Safe upper cap for free-tier APIs
        vectors = embed_batch(chunks) if chunks else []
        st.session_state.chunks = chunks
        st.session_state.vectors = vectors
        st.session_state.total_pages = total_pages
        st.session_state.pdf_name = uploaded_pdf.name
        st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if uploaded_pdf:
    if not st.session_state.chunks:
        st.error(
            "No readable text found in this PDF (it may be scanned images). Please upload a text-based PDF."
        )
    else:
        st.caption(
            f"Indexed {len(st.session_state.chunks)} chunks across {st.session_state.total_pages} pages (batch-embedded)"
        )

        if question := st.chat_input("Ask anything about your PDF..."):
            st.chat_message("user").write(question)
            st.session_state.messages.append({"role": "user", "content": question})

            try:
                with st.spinner("Searching relevant chunks..."):
                    q_vec = embed_batch([question])[0]
                    scored = [
                        (cosine_similarity(q_vec, vec), chunk)
                        for vec, chunk in zip(
                            st.session_state.vectors, st.session_state.chunks
                        )
                    ]
                    scored.sort(key=lambda x: x[0], reverse=True)
                    top_context = "\n\n---\n\n".join(chunk for _, chunk in scored[:top_k])

                    prompt = (
                        f"Document metadata: Total pages = {st.session_state.total_pages}.\n"
                        f"Answer in {style} style using ONLY the document metadata and these retrieved excerpts. "
                        f"Cite [Page X] when relevant.\n\n"
                        f"Excerpts:\n{top_context}\n\nQuestion: {question}"
                    )
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite", contents=prompt
                    )

                st.chat_message("assistant").write(response.text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response.text}
                )

                with st.expander(f"View Top {top_k} Retrieved Chunks & Similarity Scores"):
                    for score, chunk in scored[:top_k]:
                        st.markdown(f"**Score: `{score:.3f}`**")
                        st.write(chunk)
                        st.divider()
            except Exception as e:
                st.error(f"Temporary API error, please try asking again: {e}")
else:
    st.info("Upload a PDF above to build its vector index.")