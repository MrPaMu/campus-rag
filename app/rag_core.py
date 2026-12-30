"""RAG 核心流水线：命令行与 HTTP 服务共用同一套参数与 Prompt。

参数刻意与 eval/run_eval.py 保持一致（chunk 500 / overlap 80 / k=3 / 同一 Prompt），
这样 API 的表现可以直接用第二周测出的 96.4% / 88.9% 来说明，不需要重新评测。
"""

import os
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
from langchain_chroma import Chroma
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

_embeddings = None
_vectorstore = None
_chain = None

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
    get_chain()
    docs = load_documents()
    return {
        "documents": [d.metadata["source"] for d in docs],
        "chunks": vs._collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "default_k": DEFAULT_K,
        "warmup_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def answer(question: str, k: int = DEFAULT_K) -> dict:
    """检索 Top-k 并生成带引用的回答，同时返回可核验的片段与距离。"""
    started = time.perf_counter()
    vs = get_vectorstore()
    hits = vs.similarity_search_with_score(question, k=k)

    result = get_chain().invoke(
        {"input_documents": [doc for doc, _ in hits], "question": question}
    )
    text = result["output_text"] if isinstance(result, dict) else str(result)

    sources = [
        {
            "file": doc.metadata.get("source", "unknown"),
            "snippet": doc.page_content[:150] + ("..." if len(doc.page_content) > 150 else ""),
            "distance": round(float(score), 4),
        }
        for doc, score in hits
    ]
    return {
        "question": question,
        "answer": text.strip(),
        "sources": sources,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }
