"""批量跑评测集，输出待人工判定的 results.csv。

人工只需要填最后三列：回答正确(是/否)、引用准确(是/否)、备注。
前面的“自动提示”只做机械校验，不替代人工判定。
"""

import csv
import json
import os
import re
import shutil
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langchain_classic.chains.question_answering import load_qa_chain

BASE = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent

load_dotenv(dotenv_path=BASE / ".env")

# ---------- 构建检索库（与 rag_minimal.py 同参数）----------
docs = []
for file in sorted(os.listdir(BASE / "docs")):
    if file.endswith((".txt", ".md")):
        path = BASE / "docs" / file
        with open(path, encoding="utf-8") as f:
            docs.append(Document(page_content=f.read(), metadata={"source": file}))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
)
chunks = splitter.split_documents(docs)

if (BASE / "chroma_db").exists():
    shutil.rmtree(BASE / "chroma_db")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(BASE / "chroma_db"),
)
print(f"检索库就绪：{len(chunks)} 个片段")

# ---------- 引用溯源链（与 rag_minimal.py 一致）----------
document_prompt = PromptTemplate(
    input_variables=["page_content", "source"],
    template="【来源：{source}】\n{page_content}\n---",
)
qa_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""请根据以下提供的校园规章上下文回答问题。
回答时必须在每个关键结论后，用【来源：文件名】的格式标注依据。
如果上下文中没有足够信息，请直接说“根据现有文档无法回答”，不要编造。

上下文：
{context}

问题：{question}

回答：""",
)
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    temperature=0.1,
)
qa_chain = RetrievalQA(
    combine_documents_chain=load_qa_chain(
        llm, chain_type="stuff", prompt=qa_prompt, document_prompt=document_prompt
    ),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
)

# ---------- 逐条跑 ----------
questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
rows = []

for i, item in enumerate(questions, 1):
    result = qa_chain.invoke({"query": item["question"]})
    answer = result["result"].strip()
    retrieved = [d.metadata.get("source", "unknown") for d in result["source_documents"]]
    cited = re.findall(r"【来源[:：]\s*([^】]+?)】", answer)

    hints = []
    if "无法回答" in answer or "没有足够信息" in answer:
        hints.append("疑似拒答")
    if not cited:
        hints.append("无引用")
    illegal = [c for c in cited if Path(c.strip()).name not in retrieved]
    if illegal:
        hints.append("引用不在检索结果中:" + ",".join(sorted(set(illegal))))

    rows.append(
        {
            "id": item["id"],
            "类型": item["type"],
            "问题": item["question"],
            "参考答案": item["reference_answer"],
            "期望来源": item["source_file"] or "（文档未涉及，应拒答）",
            "模型回答": answer,
            "引用文件": ";".join(dict.fromkeys(cited)) if cited else "（无）",
            "检索来源": ";".join(dict.fromkeys(retrieved)),
            "自动提示": ";".join(hints) if hints else "",
            "回答正确": "",
            "引用准确": "",
            "备注": "",
        }
    )
    print(f"[{i}/{len(questions)}] {item['id']} 完成 | 引用 {len(cited)} 处 | {','.join(hints)}")

out = EVAL_DIR / "results.csv"
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"\n已写入 {out}")
print(f"共 {len(rows)} 条：直接可答 {sum(r['类型'] == '直接可答' for r in rows)} 条，"
      f"条件判断 {sum(r['类型'] == '条件判断' for r in rows)} 条，"
      f"不可回答 {sum(r['类型'] == '不可回答' for r in rows)} 条")
print(f"给出了引用的：{sum(1 for r in rows if r['引用文件'] != '（无）')} 条")
print("接下来打开 results.csv 填「回答正确」「引用准确」两列（是/否），再统计两个比率。")
