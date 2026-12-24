
import os
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="AI Knowledge Base",
    page_icon="📚",
    layout="wide",
)

st.title("📚 AI-Powered Knowledge Base")
st.caption(
    "Upload PDF documents and ask questions. "
    "Answers are grounded in your PDFs with page citations."
)

api_key = os.getenv("GEMINI_API_KEY", "").strip()

if not api_key or api_key == "your_api_key_here":
    st.warning("Add your Gemini API key to the .env file, then restart the app.")
    st.stop()


@st.cache_resource
def get_embeddings(key):
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=key,
    )


def build_vector_store(uploaded_files):
    all_docs = []

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".pdf"
        ) as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_path = tmp.name

        try:
            loader = PyPDFLoader(temp_path)
            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            all_docs.extend(docs)

        finally:
            Path(temp_path).unlink(missing_ok=True)

    if not all_docs:
        raise ValueError(
            "No readable text was found in the uploaded PDFs."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,
    )

    chunks = splitter.split_documents(all_docs)

    if not chunks:
        raise ValueError(
            "Could not create text chunks from these PDFs."
        )

    # In-memory ChromaDB: avoids Windows file-lock errors.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(api_key),
        collection_name=f"pdf_knowledge_{uuid.uuid4().hex}",
    )

    return vector_store, len(all_docs), len(chunks)


def extract_answer_text(content):
    """Extract readable text from Gemini response content."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

        return "\n\n".join(
            part for part in text_parts if part
        )

    if isinstance(content, dict):
        return content.get("text", str(content))

    return str(content)


def answer_question(vector_store, question):
    docs = vector_store.similarity_search(question, k=4)

    if not docs:
        return (
            "I couldn't find relevant information "
            "in the uploaded PDFs.",
            [],
        )

    context_parts = []
    sources = []

    for doc in docs:
        page = int(doc.metadata.get("page", 0)) + 1
        source = doc.metadata.get("source", "Uploaded PDF")

        context_parts.append(
            f"[Source: {source}, page {page}]\n"
            f"{doc.page_content}"
        )

        sources.append((source, page))

    context = "\n\n---\n\n".join(context_parts)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a careful PDF knowledge assistant. "
            "Answer only using the CONTEXT. "
            "If the answer is not present in the context, "
            "say you cannot find it in the uploaded documents. "
            "Do not make up facts. "
            "Give a clear, well-formatted answer. "
            "Do not return JSON or dictionary structures."
        ),
        (
            "human",
            "QUESTION:\n{question}\n\nCONTEXT:\n{context}"
        ),
    ])

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.2,
        google_api_key=api_key,
    )

    response = (prompt | llm).invoke({
        "question": question,
        "context": context,
    })

    answer = extract_answer_text(response.content)

    return answer, sorted(set(sources))


if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


with st.sidebar:
    st.header("1. Add PDF documents")

    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button(
        "Process PDFs",
        type="primary",
        use_container_width=True,
    ):
        if not uploaded_files:
            st.error("Please upload at least one PDF.")

        else:
            with st.spinner(
                "Reading PDFs, creating chunks and saving embeddings..."
            ):
                try:
                    store, page_count, chunk_count = (
                        build_vector_store(uploaded_files)
                    )

                    st.session_state.vector_store = store
                    st.session_state.chat_history = []

                    st.success(
                        f"Processed {len(uploaded_files)} PDF(s), "
                        f"{page_count} page(s), "
                        f"{chunk_count} text chunk(s)."
                    )

                except Exception as exc:
                    st.error(f"Could not process the PDFs: {exc}")

    if st.button(
        "Clear knowledge base",
        use_container_width=True,
    ):
        st.session_state.vector_store = None
        st.session_state.chat_history = []

        st.success("Knowledge base cleared.")


st.subheader("2. Ask questions about your PDFs")

if st.session_state.vector_store is None:
    st.info(
        "Upload PDF files in the sidebar and click "
        "**Process PDFs** to begin."
    )

else:
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

            if item.get("sources"):
                with st.expander("Sources"):
                    for source, page in item["sources"]:
                        st.write(f"📄 {source} — page {page}")

    question = st.chat_input(
        "Ask a question from your uploaded documents..."
    )

    if question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner(
                "Searching your PDFs and preparing an answer..."
            ):
                try:
                    answer, sources = answer_question(
                        st.session_state.vector_store,
                        question,
                    )

                    st.markdown(answer)

                    if sources:
                        st.markdown("**Sources**")

                        for source, page in sources:
                            st.write(
                                f"📄 {source} — page {page}"
                            )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")
