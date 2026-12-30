"""FastAPI 服务：把 RAG 流水线封装成 HTTP 接口。

启动：uvicorn app.main:app --host 0.0.0.0 --port 8000
文档：http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import rag_core


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    k: int = Field(rag_core.DEFAULT_K, ge=1, le=10, description="检索片段数")


class SourceItem(BaseModel):
    file: str = Field(..., description="来源文件名")
    snippet: str = Field(..., description="命中的原文片段（前 150 字）")
    distance: float | None = Field(None, description="向量距离，越小越相关；仅 BM25 命中时为 null")
    bm25: float | None = Field(None, description="BM25 分值，越高越相关；仅向量命中时为 null")
    fused_score: float | None = Field(None, description="RRF 融合分数，hybrid 模式下用于排序")
    retriever: str = Field(..., description="命中来源：vector / bm25 / vector+bm25")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
    retrieval_mode: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时建索引 / 加载已有索引，避免首个请求承担模型初始化耗时
    app.state.rag_info = rag_core.ensure_ready()
    yield


app = FastAPI(
    title="校园规章 RAG 问答 API",
    description="基于 bge-small-zh + Chroma + DeepSeek 的规章问答服务，回答自带引用来源。",
    version="0.3.0",
    lifespan=lifespan,
)


@app.get("/health", summary="健康检查")
def health():
    return {"status": "ok", **app.state.rag_info}


@app.post("/query", response_model=QueryResponse, summary="提问")
def query(req: QueryRequest):
    try:
        return rag_core.answer(req.question, k=req.k)
    except Exception as exc:  # LLM 鉴权失败、余额不足等都会落到这里
        raise HTTPException(status_code=502, detail=f"生成失败：{exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
