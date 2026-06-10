from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os

from backend.rag import CourseAgent

app = FastAPI(title="PDF Course Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = CourseAgent()


# ── Schemas ──────────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    answer: str
    sources: list


# ── Routes ───────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers PDF sont acceptés.")
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Fichier trop volumineux (max 20 Mo).")
    n_chunks = agent.ingest_pdf(content, file.filename)
    return {
        "message": f"✅ '{file.filename}' ingéré avec succès.",
        "chunks": n_chunks,
    }


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(body: QuestionRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")
    answer, sources = agent.ask(body.question)
    return QuestionResponse(answer=answer, sources=sources)


@app.post("/reset-memory")
async def reset_memory():
    agent.reset_memory()
    return {"message": "Historique de conversation effacé."}


@app.post("/reset-all")
async def reset_all():
    agent.reset_all()
    return {"message": "Base vectorielle et historique effacés."}


@app.get("/status")
async def status():
    from rag import vectorstore_exists
    return {
        "ready": vectorstore_exists(),
        "message": "PDF chargés, prêt à répondre." if vectorstore_exists() else "Aucun PDF chargé.",
    }


# ── Serve frontend ────────────────────────────────────────────────────────────

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
