"""检索层 A/B 对照：纯向量 vs 向量+BM25 混合（RRF 融合）。

只评测「检索」这一层，不调用大模型 —— 所以结果是确定性的、可复现的，
也不消耗 API 额度。指标是「期望来源文件是否出现在 Top-N 里」。

用法：
    python eval/compare_retrieval.py
"""

import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from app import rag_core  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
CUTOFFS = (1, 3, 5)
TOP_N = max(CUTOFFS)

questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
answerable = [q for q in questions if q.get("source_file")]
print(f"评测集 {len(questions)} 条，其中可判定检索的 {len(answerable)} 条"
      f"（{len(questions) - len(answerable)} 条不可回答题不参与检索指标）")

rag_core.get_vectorstore()
rag_core.get_bm25(rag_core.get_vectorstore())
print("向量索引与 BM25 索引就绪\n")


def run(mode: str, question: str) -> list[str]:
    rag_core.RETRIEVAL_MODE = mode
    hits = rag_core.retrieve(question, k=TOP_N)
    return [h["doc"].metadata.get("source", "") for h in hits]


rows = []
for item in answerable:
    expected = item["source_file"]
    vec = run("vector", item["question"])
    hyb = run("hybrid", item["question"])

    def rank(files: list[str]) -> int | None:
        return files.index(expected) + 1 if expected in files else None

    rows.append(
        {
            "id": item["id"],
            "类型": item["type"],
            "问题": item["question"],
            "期望来源": expected,
            "纯向量名次": rank(vec) or "未命中",
            "混合检索名次": rank(hyb) or "未命中",
            "纯向量Top5": ";".join(dict.fromkeys(vec)),
            "混合Top5": ";".join(dict.fromkeys(hyb)),
        }
    )


def hit_rate(mode_key: str, n: int) -> float:
    hits = 0
    for r in rows:
        rk = r[mode_key]
        if rk != "未命中" and rk <= n:
            hits += 1
    return hits / len(rows)


print("=" * 62)
print(f"{'指标':<16}{'纯向量':>12}{'混合检索':>14}{'变化':>10}")
print("-" * 62)
for n in CUTOFFS:
    v, h = hit_rate("纯向量名次", n), hit_rate("混合检索名次", n)
    delta = (h - v) * 100
    print(f"{f'来源命中@{n}':<16}{v * 100:>11.1f}%{h * 100:>13.1f}%{delta:>+9.1f}pp")
print("-" * 62)

improved = [r for r in rows if r["混合检索名次"] != "未命中" and (
    r["纯向量名次"] == "未命中" or r["混合检索名次"] < r["纯向量名次"])]
degraded = [r for r in rows if r["纯向量名次"] != "未命中" and (
    r["混合检索名次"] == "未命中" or r["混合检索名次"] > r["纯向量名次"])]

print(f"混合检索改善：{len(improved)} 条 | 变差：{len(degraded)} 条 | 持平：{len(rows) - len(improved) - len(degraded)} 条")
for r in improved:
    print(f"  ↑ {r['id']}  {r['纯向量名次']} → {r['混合检索名次']}  {r['问题'][:28]}")
for r in degraded:
    print(f"  ↓ {r['id']}  {r['纯向量名次']} → {r['混合检索名次']}  {r['问题'][:28]}")

out = EVAL_DIR / "retrieval_compare.csv"
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\n逐条结果已写入 {out}")
