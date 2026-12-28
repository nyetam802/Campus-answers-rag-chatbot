# Campus Answers: local university RAG chatbot

A small, local-first retrieval-augmented generation (RAG) web app. Upload university
PDF, TXT, and Markdown documents, search their contents by meaning, and ask questions
using your local Ollama model. It can also search the shared ICT University Knowledge
Base API and cite its verified documents.

## Requirements

- Python 3.10 or later
- Ollama running on this computer
- A chat model, such as `qwen2.5:1.5b`
- An embedding model, such as `nomic-embed-text`

In PowerShell, download the embedding model if you do not already have it:

```powershell
ollama pull nomic-embed-text
```

Install the Python dependencies and start the app:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open <http://127.0.0.1:8000> in your browser. Ollama should be running locally; the
app's status indicator will report if either configured model is missing.

## Connect the shared university knowledge base

The app supports the shared database at
[`Egbemichel/ictukb`](https://github.com/Egbemichel/ictukb). Its API key is issued by
the database maintainers; request a key before using the shared search. Do not put an
API key in source code or commit it to Git.

Copy `.env.example` to `.env`, add the key, then start the server with that environment
file:

```powershell
Copy-Item .env.example .env
notepad .env
python -m uvicorn app:app --reload --env-file .env
```

Set `KB_API_KEY` in `.env` to the key from the maintainers. When the key is configured,
chat questions use the shared API's `/v1/search` endpoint. The app only generates an
answer when the API reports high confidence, cites document titles and links, and
warns when a returned document is marked stale. Without the key, the app continues to
answer from documents uploaded into its local knowledge base. The API key is never sent
to the browser.

## Configure models and storage

The defaults are `qwen2.5:1.5b` for answers and `nomic-embed-text` for semantic
embeddings. Set these environment variables before starting the server to change them:

```powershell
$env:OLLAMA_CHAT_MODEL = "qwen2.5:1.5b"
$env:OLLAMA_EMBED_MODEL = "nomic-embed-text"
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:KB_API_URL = "https://ictkb-api.ictkb-api-worker.workers.dev"
$env:KB_API_KEY = "your-key-from-the-maintainers"
$env:RAG_DATABASE_PATH = "data/rag.sqlite3"
```

The database stores document names, text chunks, and embeddings locally in SQLite.
Uploaded files are indexed but not retained as originals. Add the common university
database API key to use the shared knowledge base; the local upload feature is
available when the shared API key is not configured.

## Notes

- Scanned/image-only PDFs need OCR before their text can be indexed.
- Keep uploaded material and questions appropriate for your university's policies.
- This is a starter project: it does not yet include user accounts, shared-database
  access, or multi-user permissions.
