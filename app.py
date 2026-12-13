import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.title("Lecture Notes Q&A Bot")

uploaded_pdf = st.file_uploader("Upload your lecture PDF", type="pdf")
question = st.text_input("Ask a question about this PDF:")

if uploaded_pdf and question:
    reader = PdfReader(uploaded_pdf)
    pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    with st.spinner("Reading notes and thinking..."):
        prompt = f"Answer using only these notes:\n\n{pdf_text[:30000]}\n\nQuestion: {question}"
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
    st.write(response.text)