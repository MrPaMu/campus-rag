"""批量跑评测集，输出待人工判定的 results.csv。

检索与生成全部复用 app/rag_core.py —— 评测和服务端跑的是同一份代码、同一组参数，
这样评测数字才能直接用来解释 API 的表现。

人工只需要填最后三列：回答正确(是/否)、引用准确(是/否)、备注。
前面的“自动提示”只做机械校验，不替代人工判定。

用法：
    python eval/run_eval.py                      # 默认 hybrid（向量 + BM25）
    RETRIEVAL_MODE=vector python eval/run_eval.py  # 纯向量基线
"""

import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from app import rag_core  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent

rag_core.get_vectorstore(rebuild=True)
info = rag_core.ensure_ready()
print(f"检索库就绪：{info['chunks']} 个片段 | 检索模式：{info['retrieval_mode']}")

questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
rows = []

for i, item in enumerate(questions, 1):
    result = rag_core.answer(item["question"], k=rag_core.DEFAULT_K)
    answer = result["answer"]
    retrieved = list(dict.fromkeys(s["file"] for s in result["sources"]))
    cited = rag_core.extract_citations(answer)

    hints = []
    if "无法回答" in answer or "没有足够信息" in answer:
        hints.append("疑似拒答")
    if not cited:
        hints.append("无引用")
    illegal = [c for c in cited if Path(c.strip()).name not in retrieved]
    if illegal:
        hints.append("引用不在检索结果中:" + ",".join(sorted(set(illegal))))
    if result["retrieval_mode"] == "hybrid":
        modes = dict.fromkeys(s["retriever"] for s in result["sources"])
        hints.append("命中方式:" + "/".join(modes))

    rows.append(
        {
            "id": item["id"],
            "类型": item["type"],
            "问题": item["question"],
            "参考答案": item["reference_answer"],
            "期望来源": item["source_file"] or "（文档未涉及，应拒答）",
            "模型回答": answer,
            "引用文件": ";".join(dict.fromkeys(cited)) if cited else "（无）",
            "检索来源": ";".join(retrieved),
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
