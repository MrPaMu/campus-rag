"""统计 results.csv 里的两个二元判定，输出回答正确率与引用准确率。

用法：
    python eval/summarize.py                # 默认读 eval/results.csv
    python eval/summarize.py <csv路径>       # 读指定文件

判定列只接受「是」或「否」。
「引用文件」为（无）的行，引用准确列留空即可，这部分不计入引用准确率分母。
"""

import csv
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results.csv"

YES = "是"
NO = "否"
VALID = {YES, NO, ""}

rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8-sig")))
if not rows:
    raise SystemExit("CSV 为空，先跑 eval/run_eval.py")

# ---------- 校验填写完整性 ----------
problems = []
for r in rows:
    a, c = r["回答正确"].strip(), r["引用准确"].strip()
    if a not in VALID or c not in VALID:
        problems.append(f"{r['id']}: 回答正确='{a}' 引用准确='{c}'（只允许 是/否/留空）")
    if not a:
        problems.append(f"{r['id']}: 回答正确 未填")
    has_cite = r["引用文件"].strip() not in ("（无）", "")
    if has_cite and not c:
        problems.append(f"{r['id']}: 有引用但 引用准确 未填")

missing = [p for p in problems if "未填" in p]
if missing:
    print(f"判定尚未完成：共 {len(rows)} 条，以下 {len(missing)} 处待填\n")
    for p in problems[:40]:
        print("  -", p)
    if len(problems) > 40:
        print(f"  ... 另有 {len(problems) - 40} 处")
    raise SystemExit(1)

# ---------- 统计 ----------
def rate(hit, total):
    return f"{hit}/{total} = {hit / total * 100:.1f}%" if total else "无样本"


correct = [r for r in rows if r["回答正确"].strip() == YES]
cited_rows = [r for r in rows if r["引用文件"].strip() not in ("（无）", "")]
cite_ok = [r for r in cited_rows if r["引用准确"].strip() == YES]

print("=" * 52)
print("口径说明")
print("=" * 52)
print(f"评测集 {len(rows)} 条，覆盖直接可答、条件判断、不可回答三类。")
print("回答正确：核心结论与参考答案一致，且未出现文档外的编造内容；不可回答题拒答即记为正确。")
print(f"引用准确：仅统计给出了引用的 {len(cited_rows)} 条（另 {len(rows) - len(cited_rows)} 条无引用，不计入分母），")
print("          要求标注的来源文件及核验到的片段确实含支撑该结论的原文。")
print()
print("=" * 52)
print("总体结果")
print("=" * 52)
print(f"回答正确率：{rate(len(correct), len(rows))}")
print(f"引用准确率：{rate(len(cite_ok), len(cited_rows))}")
print()

print("=" * 52)
print("分题型")
print("=" * 52)
for t in dict.fromkeys(r["类型"] for r in rows):
    sub = [r for r in rows if r["类型"] == t]
    sub_correct = [r for r in sub if r["回答正确"].strip() == YES]
    sub_cited = [r for r in sub if r["引用文件"].strip() not in ("（无）", "")]
    sub_cite_ok = [r for r in sub_cited if r["引用准确"].strip() == YES]
    print(f"{t}（{len(sub)} 条）")
    print(f"  回答正确率：{rate(len(sub_correct), len(sub))}")
    print(f"  引用准确率：{rate(len(sub_cite_ok), len(sub_cited))}")

wrong = [r["id"] for r in rows if r["回答正确"].strip() == NO]
if wrong:
    print()
    print("回答错误的问题：" + "、".join(wrong))
