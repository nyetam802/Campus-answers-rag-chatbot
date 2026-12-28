from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from starlette.staticfiles import StaticFiles

from rag import (
    API_BASE_URL,
    API_KEY,
    CHAT_MODEL,
    EMBED_MODEL,
    RagError,
    answer_question,
    initialize_database,
    ingest_document,
    knowledge_base_stats,
    model_is_installed,
    ollama_models,
)


MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="University Student RAG Chatbot", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    shared_knowledge_base_enabled = bool(API_KEY)
    try:
        models = ollama_models()
        ollama_available = True
        error = None
    except RagError as exc:
        models = set()
        ollama_available = False
        error = str(exc)
    return {
        "ollama_available": ollama_available,
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBED_MODEL,
        "chat_model_installed": model_is_installed(CHAT_MODEL, models),
        "embedding_model_installed": model_is_installed(EMBED_MODEL, models),
        "shared_knowledge_base_enabled": shared_knowledge_base_enabled,
        "shared_knowledge_base_url": API_BASE_URL,
        "knowledge_base": knowledge_base_stats(),
        "error": error,
    }


@app.post("/api/upload")
def upload_document(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "document").name
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Upload a PDF, TXT, or Markdown file.")

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The maximum upload size is 15 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        if extension == ".pdf":
            pages = PdfReader(BytesIO(content)).pages
            text = "\n".join(page.extract_text() or "" for page in pages)
        else:
            text = content.decode("utf-8-sig")
    except PdfReadError as exc:
        raise HTTPException(status_code=400, detail=f"Could not read the PDF: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400, detail="Text files must use UTF-8 encoding."
        ) from exc

    try:
        result = ingest_document(filename, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RagError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"filename": filename, **result}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")
    try:
        return answer_question(question)
    except RagError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
