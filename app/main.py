from __future__ import annotations
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv
from app.rag import PolicyKnowledgeBase, GroundedAnswerer

load_dotenv()

kb: PolicyKnowledgeBase | None = None
answerer: GroundedAnswerer | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global kb, answerer
    kb = PolicyKnowledgeBase()
    answerer = GroundedAnswerer(kb)
    yield

app = FastAPI(title="Kestrel Nova Policy Assistant", version="1.0.0", lifespan=lifespan)

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value

class Citation(BaseModel):
    doc_id: str
    section: str
    quote: str

class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[Citation]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if kb is None or answerer is None:
        raise HTTPException(status_code=500, detail="Knowledge base is not ready")
    try:
        top_k = max(1, min(int(os.getenv("TOP_K", "8")), 10))
        evidence = kb.retrieve(payload.question, top_k=top_k)
        result = answerer.answer(payload.question, evidence)
        return AskResponse(question=payload.question, **result)
    except Exception as exc:
        # A provider/index failure is a real server error, never a successful refusal.
        raise HTTPException(status_code=500, detail=f"Unable to process question: {type(exc).__name__}") from exc

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=422, content={"error": "question must be a non-empty string of 1 to 1000 characters"})

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    from fastapi.responses import JSONResponse
    detail = getattr(exc, "detail", "Internal server error")
    return JSONResponse(status_code=500, content={"error": str(detail)})
