from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class HashEmbeddings(Embeddings):
    """Lightweight local embeddings to keep the demo runnable without API keys."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class RAGService:
    """RAG service for document ingestion, deduplication, and retrieval."""

    def __init__(self, persist_directory: str = "./chroma_db") -> None:
        self.persist_directory = persist_directory
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        self.embeddings = self._build_embeddings()
        self.vectorstore = Chroma(
            collection_name="knowledge_base",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    def _build_embeddings(self):
        """Prefer DeepSeek/OpenAI embeddings; fall back to a local Hugging Face model."""
        api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        if api_key:
            api_base = (
                os.getenv("DEEPSEEK_API_BASE")
                or os.getenv("OPENAI_API_BASE")
                or os.getenv("OPENAI_BASE_URL")
                or "https://api.deepseek.com"
            )
            model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
            return OpenAIEmbeddings(
                model=model,
                api_key=api_key,
                base_url=api_base,
            )

        return HashEmbeddings()

    def _load_documents(self, file_path: str) -> List[Document]:
        suffix = Path(file_path).suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding="utf-8")
        return loader.load()

    def _fingerprint(self, file_path: str) -> str:
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _already_ingested(self, file_hash: str) -> bool:
        existing = self.vectorstore.get(where={"file_hash": file_hash}, include=[])
        return bool(existing.get("ids"))

    def upload_and_process_file(self, file_path: str) -> dict:
        """Load a file, chunk it, embed it, and store it in Chroma."""
        if not Path(file_path).exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_hash = self._fingerprint(file_path)
        if self._already_ingested(file_hash):
            return {
                "file_path": file_path,
                "file_hash": file_hash,
                "status": "skipped",
                "message": "该文件已入库，跳过重复处理。",
                "chunks": 0,
            }

        documents = self._load_documents(file_path)
        chunks = self.text_splitter.split_documents(documents)

        for index, chunk in enumerate(chunks):
            chunk.metadata = {
                **(chunk.metadata or {}),
                "source_file": str(Path(file_path).resolve()),
                "file_name": Path(file_path).name,
                "file_hash": file_hash,
                "chunk_index": index,
            }

        if chunks:
            self.vectorstore.add_documents(chunks)
            self.vectorstore.persist()

        return {
            "file_path": file_path,
            "file_hash": file_hash,
            "status": "processed",
            "chunks": len(chunks),
            "message": "文件已成功切片并向量化入库。",
        }

    def ingest_file(self, uploaded_file) -> dict:
        temp_path = Path(self.persist_directory) / f"_tmp_{uploaded_file.filename}"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.file.read())
            return self.upload_and_process_file(str(temp_path))
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def query_knowledge_base(self, question: str) -> str:
        """Retrieve top-3 relevant chunks and generate a grounded answer with DeepSeek."""
        docs = self.vectorstore.similarity_search(question, k=3)
        context = "\n\n".join(
            f"[片段{i + 1}] {doc.page_content}" for i, doc in enumerate(docs)
        )

        if not context.strip():
            return "抱歉，在公司现有的知识库中未查到相关规定，请联系 HR 或相关负责人。"

        prompt = (
            "你是一个企业专属 AI 助手。请严格根据以下【已知信息】来回答用户的【问题】。"
            "如果问题在已知信息中没有提及，请直接回答‘抱歉，在公司现有的知识库中未查到相关规定，请联系 HR 或相关负责人。’，"
            "绝对不允许胡说八道或凭借自身知识盲目捏造。\n"
            f"【已知信息】：{context}\n"
            f"【问题】：{question}"
        )

        api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            return (
                "当前未配置 DEEPSEEK_API_KEY 或 OPENAI_API_KEY，已完成知识库检索。\n\n"
                f"检索到的相关内容如下：\n\n{context}"
            )

        chat = ChatOpenAI(
            model=os.getenv("CHAT_MODEL", "deepseek-chat"),
            api_key=api_key,
            base_url=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
            temperature=0,
        )
        response = chat.invoke([HumanMessage(content=prompt)])
        return response.content.strip()

    def ask(self, question: str, k: int = 4) -> dict:
        docs = self.vectorstore.similarity_search(question, k=k)
        context = "\n\n".join(doc.page_content for doc in docs)
        sources = [doc.metadata for doc in docs]
        return {
            "question": question,
            "context": context,
            "sources": sources,
            "answer": self.query_knowledge_base(question),
        }
