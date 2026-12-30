"""RAG 核心流水线：命令行与 HTTP 服务共用同一套参数与 Prompt。

参数刻意与 eval/run_eval.py 保持一致（chunk 500 / overlap 80 / k=3 / 同一 Prompt），
这样 API 的表现可以直接用第二周测出的 96.4% / 88.9% 来说明，不需要重新评测。
"""

import logging
import os
import re
import shutil
import time
from pathlib import Path

# 国内直连 huggingface.co 会超时，必须在导入 huggingface_hub 之前设置镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 模型已在本地缓存时走离线模式：否则每次启动都会联网校验版本，被镜像限流（429）会卡住启动
_HF_HUB = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
_CACHE_DIR = "models--" + os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5").replace("/", "--")
if any(_HF_HUB.glob(_CACHE_DIR)):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from dotenv import load_dotenv
import jieba
from langchain_chroma import Chroma
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

jieba.setLogLevel(logging.WARNING)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "docs"
PERSIST_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
DEFAULT_K = 3
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")

# 检索策略：hybrid = 向量召回 + BM25 关键词召回，用 RRF 融合；vector = 纯向量基线
# 保留 vector 模式是为了能做 A/B 对照（eval/compare_retrieval.py 用同一份代码跑两路）
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
VECTOR_CANDIDATES = 20   # 每路先各召回 20 条候选，再融合
BM25_CANDIDATES = 20
RRF_K = 60               # RRF 平滑常数，经验值

SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

_embeddings = None
_vectorstore = None
_chain = None
_bm25 = None
_bm25_docs: list[Document] = []

CITATION_RE = re.compile(r"【来源[:：]\s*([^】]+?)】")


def extract_citations(text: str) -> list[str]:
    """从回答正文里抽出【来源：xxx】标注的文件名，供评测脚本核对引用。"""
    return CITATION_RE.findall(text)

# ---------- Prompt：来源注入 + 强制标注 ----------
DOCUMENT_PROMPT = PromptTemplate(
    input_variables=["page_content", "source"],
    template="【来源：{source}】\n{page_content}\n---",
)

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""请根据以下提供的校园规章上下文回答问题。
回答时必须在每个关键结论后，用【来源：文件名】的格式标注依据。
如果上下文中没有足够信息，请直接说“根据现有文档无法回答”，不要编造。

上下文：
{context}

问题：{question}

回答：""",
)


def load_documents() -> list[Document]:
    """读取 docs/ 下的 .txt 与 .md，metadata 只保留文件名（与评测口径一致）。"""
    docs = []
    for file in sorted(os.listdir(DOCS_DIR)):
        if not file.endswith((".txt", ".md")):
            continue
        with open(DOCS_DIR / file, encoding="utf-8") as f:
            docs.append(Document(page_content=f.read(), metadata={"source": file}))
    if not docs:
        raise RuntimeError(f"{DOCS_DIR} 下没有可用的 .txt / .md 文档")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
    )
    return splitter.split_documents(docs)


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vectorstore(rebuild: bool = False) -> Chroma:
    """默认复用磁盘上的索引；rebuild=True 时清空重建（避免追加导致重复入库）。"""
    global _vectorstore
    if _vectorstore is not None and not rebuild:
        return _vectorstore

    if rebuild and PERSIST_DIR.exists():
        shutil.rmtree(PERSIST_DIR)

    if PERSIST_DIR.exists() and any(PERSIST_DIR.iterdir()):
        _vectorstore = Chroma(
            persist_directory=str(PERSIST_DIR),
            embedding_function=get_embeddings(),
        )
    else:
        chunks = split_documents(load_documents())
        _vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=get_embeddings(),
            persist_directory=str(PERSIST_DIR),
        )
    return _vectorstore


def _tokenize(text: str) -> list[str]:
    """中文必须分词后再做关键词匹配：jieba 把“缺课累计”切成 缺课/累计，BM25 才能命中。"""
    return [t for t in jieba.lcut(text) if t.strip()]


def get_bm25(vectorstore: Chroma):
    """BM25 索引直接取自向量库里的同一批片段，保证两路召回的语料完全一致。"""
    global _bm25, _bm25_docs
    if _bm25 is None:
        data = vectorstore.get(include=["documents", "metadatas"])
        _bm25_docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])
        ]
        _bm25 = BM25Okapi([_tokenize(d.page_content) for d in _bm25_docs])
    return _bm25, _bm25_docs


def _vector_candidates(question: str, n: int) -> list[dict]:
    vs = get_vectorstore()
    total = vs._collection.count()
    hits = vs.similarity_search_with_score(question, k=min(n, total))
    return [{"doc": doc, "distance": float(score)} for doc, score in hits]


def _bm25_candidates(question: str, n: int) -> list[dict]:
    vs = get_vectorstore()
    bm25, docs = get_bm25(vs)
    scores = bm25.get_scores(_tokenize(question))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [{"doc": docs[i], "bm25": float(scores[i])} for i in order if scores[i] > 0]


def retrieve(question: str, k: int = DEFAULT_K) -> list[dict]:
    """返回 Top-k 片段。hybrid 模式用 RRF 融合两路排名，vector 模式走纯向量基线。"""
    vector_hits = _vector_candidates(question, VECTOR_CANDIDATES if RETRIEVAL_MODE == "hybrid" else k)

    if RETRIEVAL_MODE != "hybrid":
        return [
            {"doc": h["doc"], "distance": h["distance"], "bm25": None,
             "fused_score": None, "retriever": "vector"}
            for h in vector_hits
        ]

    keyword_hits = _bm25_candidates(question, BM25_CANDIDATES)

    # RRF：score = Σ 1/(RRF_K + rank)，只用排名不用原始分数，避免向量距离与 BM25 分值量纲不可比
    fused: dict[tuple, dict] = {}
    for rank, hit in enumerate(vector_hits, 1):
        doc = hit["doc"]
        key = (doc.metadata.get("source"), doc.page_content)
        item = fused.setdefault(
            key, {"doc": doc, "fused_score": 0.0, "distance": None, "bm25": None, "retriever": []}
        )
        item["fused_score"] += 1.0 / (RRF_K + rank)
        item["distance"] = hit["distance"]
        item["retriever"].append("vector")

    for rank, hit in enumerate(keyword_hits, 1):
        doc = hit["doc"]
        key = (doc.metadata.get("source"), doc.page_content)
        item = fused.setdefault(
            key, {"doc": doc, "fused_score": 0.0, "distance": None, "bm25": None, "retriever": []}
        )
        item["fused_score"] += 1.0 / (RRF_K + rank)
        item["bm25"] = hit["bm25"]
        item["retriever"].append("bm25")

    ranked = sorted(fused.values(), key=lambda x: x["fused_score"], reverse=True)[:k]
    for item in ranked:
        item["retriever"] = "+".join(item["retriever"])
    return ranked


def get_chain():
    global _chain
    if _chain is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("未配置 DEEPSEEK_API_KEY，请检查项目根目录的 .env")
        llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=api_key,
            base_url=LLM_BASE_URL,
            temperature=0.1,
        )
        _chain = load_qa_chain(
            llm,
            chain_type="stuff",
            prompt=QA_PROMPT,
            document_prompt=DOCUMENT_PROMPT,
        )
    return _chain


def ensure_ready() -> dict:
    """服务启动时调用：建索引（或加载已有索引）并预加载模型。"""
    started = time.perf_counter()
    vs = get_vectorstore()
    if RETRIEVAL_MODE == "hybrid":
        get_bm25(vs)   # 预热 BM25 索引，避免首个请求承担建索引耗时
    get_chain()
    docs = load_documents()
    return {
        "documents": [d.metadata["source"] for d in docs],
        "chunks": vs._collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "default_k": DEFAULT_K,
        "retrieval_mode": RETRIEVAL_MODE,
        "warmup_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def answer(question: str, k: int = DEFAULT_K) -> dict:
    """检索 Top-k 并生成带引用的回答，同时返回可核验的片段与命中方式。"""
    started = time.perf_counter()
    hits = retrieve(question, k=k)

    result = get_chain().invoke(
        {"input_documents": [h["doc"] for h in hits], "question": question}
    )
    text = result["output_text"] if isinstance(result, dict) else str(result)

    sources = [
        {
            "file": h["doc"].metadata.get("source", "unknown"),
            "snippet": h["doc"].page_content[:150]
            + ("..." if len(h["doc"].page_content) > 150 else ""),
            "distance": None if h["distance"] is None else round(h["distance"], 4),
            "bm25": None if h["bm25"] is None else round(h["bm25"], 3),
            "fused_score": None if h["fused_score"] is None else round(h["fused_score"], 5),
            "retriever": h["retriever"],
        }
        for h in hits
    ]
    return {
        "question": question,
        "answer": text.strip(),
        "sources": sources,
        "retrieval_mode": RETRIEVAL_MODE,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
