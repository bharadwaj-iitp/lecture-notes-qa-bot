import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.title("Lecture Notes Q&A Bot")

# 1. Answer style dropdown (lets user control tone/format)
style = st.selectbox(
    "Answer style:",
    ["Concise Bullets", "Detailed Explanation", "Simple Hinglish"],
)

uploaded_pdf = st.file_uploader("Upload your lecture PDF", type="pdf")

# 2. Initialize chat memory once (survives Streamlit reruns)
if "messages" not in st.session_state:
    st.session_state.messages = []

# 3. Re-display all previous messages on every rerun
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# 4. Wait for user's new chat input at the bottom of the screen
if uploaded_pdf:
    reader = PdfReader(uploaded_pdf)
    st.caption(f"Loaded PDF: {len(reader.pages)} pages")
    pdf_text = "\n\n".join(
    f"[Page {i}]\n{page.extract_text() or ''}"
    for i, page in enumerate(reader.pages, start=1)
)

    if question := st.chat_input("Ask anything about your PDF..."):
        # Show and save the user's message
        st.chat_message("user").write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        # Build recent conversation context (last 6 messages)
        history = "\n".join(
            f"{m['role']}: {m['content']}" for m in st.session_state.messages[-6:]
        )

        prompt = (
            f"You are a helpful study assistant. Answer in {style} style using ONLY these notes.\n\n"
            f"Notes:\n{pdf_text[:30000]}\n\n"
            f"Recent chat:\n{history}\n\n"
            f"Current question: {question}"
        )

        with st.spinner("Thinking..."):
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )

        # Show and save the AI's reply
        st.chat_message("assistant").write(response.text)
        st.session_state.messages.append({"role": "assistant", "content": response.text})
else:
    st.info("Upload a PDF above to start chatting.")