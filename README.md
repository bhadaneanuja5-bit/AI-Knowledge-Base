# AI-Powered Knowledge Base (Week 2)

A beginner-friendly Retrieval-Augmented Generation (RAG) application. Upload PDF documents, index their content in ChromaDB, ask questions, and receive answers grounded in the PDFs with source page references.

## Features

- Upload one or more PDF files.
- Extract PDF text and split it into overlapping chunks.
- Create embeddings with Gemini.
- Store and retrieve chunks using ChromaDB.
- Ask questions through a Streamlit chat interface.
- Show the source PDF name and page number for retrieved information.
- The assistant is instructed to say when the uploaded documents do not contain the answer.

## Technology

Python, Streamlit, LangChain, Gemini API, ChromaDB, PyPDF.

## Setup (Windows PowerShell)

1. Open this project folder in VS Code.
2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install packages:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

5. Open `.env` and replace `your_api_key_here` with your Gemini API key. Never upload `.env` or share your API key.

6. Run the app:

   ```powershell
   streamlit run app.py
   ```

## How to use

1. Open the local Streamlit URL shown in the terminal.
2. Upload one or more text-based PDF documents in the sidebar.
3. Click **Process PDFs** and wait for indexing to finish.
4. Ask a question in the chat box.
5. Review the answer and its source PDF/page references.

## Notes

- Scanned PDFs that contain only images may need OCR before their text can be searched.
- The app replaces the previous local ChromaDB collection when a new batch of PDFs is processed.
- The Gemini API key is read from the local `.env` file.
- Model availability can depend on the Google AI Studio project and API access. If your account does not support the configured Gemini model, change the model name in `app.py` to one available in your Google AI Studio account.

## GitHub safety

The `.env` file contains a private API key and must never be committed. `.gitignore` excludes it. Commit `.env.example`, not `.env`.
