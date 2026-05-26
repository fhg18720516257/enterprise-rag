from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from rag_service import RAGService

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Enterprise RAG Knowledge Base MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
rag_service = RAGService()


class ChatRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    allowed_suffixes = {".pdf", ".txt"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_suffixes:
        raise HTTPException(status_code=400, detail="仅支持 PDF 或 TXT 文件")

    temp_dir = Path(tempfile.mkdtemp(prefix="rag_upload_"))
    temp_path = temp_dir / (file.filename or f"upload{suffix}")

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = rag_service.upload_and_process_file(str(temp_path))
        message = "已成功加入企业知识库" if result.get("status") != "skipped" else result.get("message", "该文件已入库")
        return {"success": True, "message": message, "data": result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/chat")
async def chat(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        answer = rag_service.query_knowledge_base(question)
        return {"success": True, "data": {"question": question, "answer": answer}}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
