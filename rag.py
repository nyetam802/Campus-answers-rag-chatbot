import hashlib
import json
import math
import os
import sqlite3
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ictukb_client import API_BASE_URL, API_KEY, KnowledgeBaseError, search as search_shared_kb


OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:1.5b")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
DATABASE_PATH = Path(os.environ.get("RAG_DATABASE_PATH", "data/rag.sqlite3"))


class RagError(RuntimeError):
    """Raised when Ollama or the local knowledge base cannot serve a request."""


def _ollama_post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{OLLAMA_BASE_URL}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RagError(f"Ollama returned an error: {detail}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RagError(
            "Cannot connect to Ollama. Start Ollama and make sure it is listening "
            f"at {OLLAMA_BASE_URL}."
        ) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RagError("Ollama returned an invalid response.") from error
    if not isinstance(result, dict):
        raise RagError("Ollama returned an unexpected response.")
    return result


def ollama_models() -> set[str]:
    request = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RagError(
            "Cannot connect to Ollama. Start Ollama and make sure it is listening "
            f"at {OLLAMA_BASE_URL}."
        ) from error
    return {model["name"] for model in result.get("models", []) if "name" in model}


def model_is_installed(model: str, installed_models: set[str]) -> bool:
    return model in installed_models or (
        ":" not in model and f"{model}:latest" in installed_models
    )


def _embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    result = _ollama_post("/api/embed", {"model": EMBED_MODEL, "input": texts})
    embeddings = result.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise RagError("The embedding model returned an unexpected response.")
    try:
        return [[float(value) for value in embedding] for embedding in embeddings]
    except (TypeError, ValueError) as error:
        raise RagError("The embedding model returned invalid vector values.") from error


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL
            );
            """
        )


def ingest_document(filename: str, text: str) -> dict[str, Any]:
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("The document has no readable text.")

    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with _connect() as connection:
        existing = connection.execute(
            "SELECT id FROM documents WHERE content_hash = ?", (content_hash,)
        ).fetchone()
    if existing:
        return {"document_id": existing["id"], "chunks": 0, "duplicate": True}

    embeddings: list[list[float]] = []
    for offset in range(0, len(chunks), 32):
        embeddings.extend(_embed(chunks[offset : offset + 32]))

    document_id = str(uuid.uuid4())
    with _connect() as connection:
        connection.execute(
            "INSERT INTO documents (id, filename, content_hash) VALUES (?, ?, ?)",
            (document_id, filename, content_hash),
        )
        connection.executemany(
            "INSERT INTO chunks (document_id, text, embedding) VALUES (?, ?, ?)",
            [
                (document_id, chunk, json.dumps(embedding))
                for chunk, embedding in zip(chunks, embeddings)
            ],
        )
    return {"document_id": document_id, "chunks": len(chunks), "duplicate": False}


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def retrieve(question: str, limit: int = 4) -> list[dict[str, Any]]:
    query_embedding = _embed([question])[0]
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT chunks.text, chunks.embedding, documents.filename
            FROM chunks
            JOIN documents ON documents.id = chunks.document_id
            """
        ).fetchall()
    ranked = [
        {
            "text": row["text"],
            "filename": row["filename"],
            "score": _cosine_similarity(query_embedding, json.loads(row["embedding"])),
        }
        for row in rows
    ]
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:limit]


def answer_question(question: str) -> dict[str, Any]:
    if API_KEY:
        return _answer_from_shared_kb(question)

    if knowledge_base_stats()["chunks"] == 0:
        return {
            "answer": (
                "I don't have any university documents to search yet. Upload a PDF, "
                "TXT, or Markdown file first."
            ),
            "sources": [],
        }
    sources = retrieve(question)

    context = "\n\n".join(
        f"[{index}] Source: {source['filename']}\n{source['text']}"
        for index, source in enumerate(sources, start=1)
    )
    prompt = (
        "You are a helpful assistant for university students. Answer using only the "
        "provided university document excerpts. Do not invent policies, dates, "
        "requirements, or links. If the excerpts do not contain the answer, say that "
        "you could not find it in the uploaded documents and suggest contacting the "
        "relevant university office. Cite factual claims with the excerpt number, "
        "for example [1].\n\n"
        f"Document excerpts:\n{context}\n\n"
        f"Student question: {question}\n\nAnswer:"
    )
    response = _ollama_post(
        "/api/generate",
        {"model": CHAT_MODEL, "prompt": prompt, "stream": False},
    )
    answer = response.get("response")
    if not isinstance(answer, str) or not answer.strip():
        raise RagError("The chat model returned an empty answer.")
    return {
        "answer": answer.strip(),
        "sources": [
            {
                "filename": source["filename"],
                "title": source["filename"],
                "score": round(source["score"], 3),
            }
            for source in sources
        ],
    }


def _answer_from_shared_kb(question: str) -> dict[str, Any]:
    try:
        search_result = search_shared_kb(question, top_k=5)
    except KnowledgeBaseError as error:
        raise RagError(str(error)) from error

    results = search_result["results"]
    sources = []
    for result in results:
        document = result.get("document")
        if not isinstance(document, dict) or not isinstance(result.get("text"), str):
            raise RagError(
                "The shared knowledge-base API returned a malformed search result."
            )
        source_url = document.get("source_url")
        if not isinstance(source_url, str) or not source_url.startswith(("https://", "http://")):
            source_url = None
        sources.append(
            {
                "title": document.get("title") or document.get("id") or "University document",
                "filename": document.get("title") or document.get("id") or "University document",
                "source_url": source_url,
                "last_verified": document.get("last_verified"),
                "stale": bool(document.get("stale")),
                "text": result["text"],
            }
        )

    if search_result["confidence"] != "high" or not sources:
        return {
            "answer": (
                "I could not find a sufficiently reliable answer in the shared "
                "university knowledge base. Please check with the relevant university "
                "office."
            ),
            "sources": _public_sources(sources),
            "confidence": search_result["confidence"],
        }

    context = "\n\n".join(
        f"[{index}] {source['title']}"
        + (
            f" (last verified {source['last_verified']})"
            if source["last_verified"]
            else ""
        )
        + f"\n{source['text']}"
        for index, source in enumerate(sources, start=1)
    )
    prompt = (
        "You are a helpful assistant for ICT University students. Answer using only "
        "the shared university knowledge-base excerpts below. Do not invent policies, "
        "dates, requirements, or links. If the excerpts do not contain the answer, "
        "say you could not find it and suggest contacting the relevant university "
        "office. Cite factual claims with excerpt numbers, for example [1].\n\n"
        f"Knowledge-base excerpts:\n{context}\n\n"
        f"Student question: {question}\n\nAnswer:"
    )
    response = _ollama_post(
        "/api/generate",
        {"model": CHAT_MODEL, "prompt": prompt, "stream": False},
    )
    answer = response.get("response")
    if not isinstance(answer, str) or not answer.strip():
        raise RagError("The chat model returned an empty answer.")
    if any(source["stale"] for source in sources):
        answer = answer.strip() + "\n\nNote: some of this information may be out of date."
    else:
        answer = answer.strip()
    return {
        "answer": answer,
        "sources": _public_sources(sources),
        "confidence": search_result["confidence"],
    }


def _public_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "filename": source["filename"],
            "title": source["title"],
            "source_url": source["source_url"],
            "last_verified": source["last_verified"],
            "stale": source["stale"],
        }
        for source in sources
    ]


def knowledge_base_stats() -> dict[str, int]:
    with _connect() as connection:
        documents = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    return {"documents": documents, "chunks": chunks}
