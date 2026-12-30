"""命令行入口：单条问答，带引用溯源。

流水线本身在 app/rag_core.py，HTTP 服务（app/main.py）复用同一份实现，
参数与 eval/run_eval.py 完全一致，所以这里的表现可以用评测数字背书。
"""

from app import rag_core

if __name__ == "__main__":
    info = rag_core.ensure_ready()
    print(f"文档 {len(info['documents'])} 份 / 片段 {info['chunks']} 个 | 模型 {info['llm_model']}")

    query = "考试作弊会受到什么处理？"   # 换成你文档里真实存在的问题
    result = rag_core.answer(query)

    print("\n回答：", result["answer"])
    print("\n参考来源：")
    for item in result["sources"]:
        print(f"- {item['file']}（distance {item['distance']}）| {item['snippet'][:60]}...")
    print(f"\n耗时 {result['latency_ms']} ms")
