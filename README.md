# 校园规章问答 RAG（最小可验证版）

一个面向高校规章文档的检索增强问答系统：回答必须标注出处，效果用自建评测集量化。当前版本提供命令行入口与 FastAPI 接口，并提供 Docker 打包文件。

---

## 一、项目背景

高校规章（学籍管理、考试纪律、选课与学分）分散在多份文件中，学生查一条规定往往要翻几页 PDF，且条款之间存在引用关系。直接问通用大模型有两个硬伤：**不知道本校具体规定**，以及**会编造条款号和数字**——后者在规章场景里是致命的，一句「第十条规定……」就足以让人信以为真。

因此本项目的目标不是做一个通用问答助手，而是做一个**可验证**的垂直问答系统：

- 回答中的每个关键结论都必须能指回原文片段（引用溯源）
- 系统的表现必须能被测量，而不是凭感觉说「效果不错」（人工评测）

明确的范围边界：第一、二周只做本地 CLI 版本，不引入 Web 服务；第三周把同一套流水线封装成 HTTP 接口并补 Docker 打包，**不改动检索与生成参数**——所以第二周测出的指标对 API 同样成立，不需要重跑评测。

---

## 二、技术方案

### 数据

| 文件 | 类型 | 内容 |
| --- | --- | --- |
| `docs/学籍管理规定.txt` | 纯文本 | 入学注册、学制年限、考核成绩、转专业、休学退学（15 条）|
| `docs/考试纪律与违规处理办法.txt` | 纯文本 | 考场规则、违纪与作弊认定、处理办法、申诉（13 条）|
| `docs/选课与学分管理规则.md` | Markdown | 课程结构、选课流程、GPA、免修重修、FAQ |

三份文档均为 UTF-8 无 BOM，合计约 9.6 KB。特意混用 `.txt` 与 `.md`，用于验证两种文本格式都能被正确加载。

### 处理链路

```
docs/ ──加载──> Document ──切分──> 9 个片段 ──bge-small-zh──> 向量
                                                    │             │
                                              jieba 分词      Chroma 持久化
                                                    │             │
用户提问 ──┬── 向量召回 Top-20 ─────────────┐        │             │
           └── BM25 关键词召回 Top-20 ──────┴─ RRF 融合 ──> Top-3
                                                             │
                                        注入来源 ──> Prompt ──DeepSeek──> 带引用的回答
```

| 环节 | 选型与参数 | 理由 |
| --- | --- | --- |
| 加载 | `open()` + `langchain_core.documents.Document` | 避开已停止维护的 `langchain-community`，减少一个依赖 |
| 切分 | `RecursiveCharacterTextSplitter`，`chunk_size=500`，`chunk_overlap=80` | 分隔符按 `\n\n → \n → 。→ ！→ ？→ ；→ ，` 递归下降，优先在中文句子边界切断 |
| 向量化 | `BAAI/bge-small-zh-v1.5`（512 维，CPU，`normalize_embeddings=True`）| 中文小模型，本地推理无 API 成本，91.9 MB |
| 向量库 | Chroma，持久化到 `./chroma_db` | 轻量、零配置；每次运行前清空目录，避免重复入库 |
| 生成 | `deepseek-chat`，`temperature=0.1` | 走 OpenAI 兼容协议（`base_url=https://api.deepseek.com/v1`），中文条款场景表现稳定、成本低 |
| 检索问答 | `RetrievalQA`（`stuff`）+ `load_qa_chain`，`k=3` | 最经典的 RAG 基线：逻辑透明、便于逐层替换与归因失败原因 |
| 混合检索 | 向量召回 Top-20 + BM25（jieba 分词）Top-20，RRF 融合取 Top-3 | 纯向量对「缺课 / 旷课」这类同义改写不稳；BM25 补关键词精确匹配。RRF 只看排名不看原始分数，避免向量距离与 BM25 分值量纲不可比 |
| 引用溯源 | 自定义 `document_prompt` + `qa_prompt` | 前者把「【来源：文件名】」拼到每段上下文前；后者强制模型在每个结论后标注来源，无依据时明确拒答 |

### 引用溯源的实现

两处改动构成闭环：

```python
# ① 把来源注入上下文：模型看得见每段文字来自哪个文件
document_prompt = PromptTemplate(
    input_variables=["page_content", "source"],
    template="【来源：{source}】\n{page_content}\n---",
)

# ② 要求模型在正文标注依据，无据则拒答
qa_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""请根据以下提供的校园规章上下文回答问题。
回答时必须在每个关键结论后，用【来源：文件名】的格式标注依据。
如果上下文中没有足够信息，请直接说"根据现有文档无法回答"，不要编造。
...
""",
)
```

`return_source_documents=True` 仍然保留，用于**程序侧核验**：把回答里标注的来源，与检索返回的真实片段逐条对照，判断引用是否成立。

### 混合检索：向量 + BM25（RRF 融合）

第一版是纯向量，评测时发现一个典型失败：问「缺课累计多少会被取消考试资格」，答案在学籍文件第八条，但向量 Top-3 里一条学籍片段都没召回——向量模型把「缺课」匹配到了语义相近的「学分」，模型于是老实拒答。

改法是加一路关键词召回：

```python
# ① 中文必须先分词，否则 BM25 只能按整句匹配（jieba: 缺课累计 → 缺课 / 累计）
tokenized = [jieba.lcut(doc.page_content) for doc in chunks]
bm25 = BM25Okapi(tokenized)

# ② 两路各召回 20 条，用 RRF 融合：score = Σ 1/(60 + rank)
#    只用排名不用原始分数——向量距离越小越好、BM25 越大越好，量纲不可比
fused[key] += 1.0 / (RRF_K + rank)   # 向量路与 BM25 路各加一次
```

用环境变量切换，方便做 A/B 对照：

```bash
python eval/run_eval.py                        # 默认 hybrid
RETRIEVAL_MODE=vector python eval/run_eval.py  # 纯向量基线
```

**检索层对照结果**（`python eval/compare_retrieval.py`，25 条有标准来源的题，不调 LLM，结果确定可复现）：

| 指标 | 纯向量 | 混合检索 | 变化 |
| --- | --- | --- | --- |
| 来源命中 @1 | 92.0% | 92.0% | 持平 |
| 来源命中 @3 | 96.0% | **100.0%** | **+4.0 pp** |
| 来源命中 @5 | 100.0% | 100.0% | 持平 |

逐条看有 2 条改善、0 条变差：

| 题号 | 问题 | 纯向量名次 | 混合检索名次 |
| --- | --- | --- | --- |
| D17 | 缺课累计多少会被取消考试资格？ | 第 4（Top-3 未召回）| **第 2** |
| C07 | 转专业后原专业课程学分如何认定？ | 第 3 | **第 2** |

**为什么提升幅度看起来不大**：这套评测集只有 3 份文档、9 个片段，向量检索本来就已经接近上限（@5 已是 100%）。混合检索真正的价值体现在 **@3 的那 4 个百分点**——也就是「把正确答案挤进 Top-3」这件事，直接决定了模型能不能答出来。D17 就是最直接的证据：改之前模型拒答（判错），改之后答对。

### 环境与复现

```bash
python -m venv venv
# Windows
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

`.env` 中配置 `DEEPSEEK_API_KEY`（已加入 `.gitignore`，不会提交）。

```bash
python rag_minimal.py                 # CLI 单条问答，带引用
uvicorn app.main:app --port 8000      # 启动 HTTP 服务，文档见 /docs
python eval/run_eval.py               # 跑 28 条评测集，输出 eval/results.csv
python eval/summarize.py              # 统计两个比率
python eval/compare_retrieval.py      # 检索层 A/B：纯向量 vs 混合（不调 LLM）
```

`RETRIEVAL_MODE=vector` 可切回纯向量基线，用于对照。

### 四个已解决的环境坑

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| `ModuleNotFoundError: langchain.chains` | LangChain v1 移除了 `langchain.chains`，旧链迁到 `langchain-classic` | 改从 `langchain_classic.chains` 导入；`load_qa_chain` 同理 |
| 检索结果出现重复片段 | `Chroma.from_documents(persist_directory=...)` 是**追加**而非覆盖，重复运行会重复入库 | 构建前 `shutil.rmtree("./chroma_db")` 全量重建 |
| embedding 初始化卡住十分钟 | `HuggingFaceEmbeddings` 会联网校验模型版本，直连 huggingface.co 超时重试 | 在导入 `huggingface_hub` **之前**设 `HF_ENDPOINT=https://hf-mirror.com` |
| `python` 指向微软商店 | 进程 PATH 是启动时的快照，软链占位符抢占了命令名 | 统一用 `venv\Scripts\python.exe` 直接调用，不依赖 PATH |

---

## 三、量化结果

### 评测集构造

从三份文档人工构造 28 条问答对，覆盖三类问题：

| 类型 | 数量 | 设计目的 |
| --- | --- | --- |
| 直接可答 | 18 | 文档中有明确答案，检验基础检索与生成 |
| 条件判断 | 7 | 需结合条款条件判断（如「绩点 3.6 最多修多少学分」）|
| 不可回答 | 3 | 文档刻意未涉及（如「宿舍几点熄灯」），检验是否会编造 |

每条记录问题、人工撰写的参考答案、参考答案所在文件名与条号。运行后逐条人工判定两个二元字段。

### 判定口径

- **回答正确**：核心结论与参考答案一致，且未出现文档中不存在的编造内容。措辞不同、补充了文档内确实存在的信息，均记为正确；**基于原文的合理推导**（如「四年制最长 6 年」）也记为正确。不可回答题若拒答，记为正确。
- **引用准确**：仅统计给出了引用的条目（混合检索后为 26 条，另 2 条拒答且未给引用，不计入分母）。要求标注的来源文件与检索片段确实包含支撑该结论的原文；**为拒答而挂无关来源**记为不准确。

### 结果

| 指标 | 纯向量基线 | 混合检索（向量 + BM25）|
| --- | --- | --- |
| **回答正确率** | 27 / 28 = 96.4% | **28 / 28 = 100%** |
| **引用准确率** | 24 / 27 = 88.9% | **25 / 26 = 96.2%** |

| 题型 | 回答正确率（向量 → 混合）| 引用准确率（向量 → 混合）|
| --- | --- | --- |
| 直接可答（18） | 17/18 → **18/18** | 17/18 → **18/18** |
| 条件判断（7） | 7/7 → 7/7 | 7/7 → 7/7 |
| 不可回答（3） | 3/3 → 3/3 | 0/2 → 0/1（另 2 条拒答未挂引用）|

两个数字的变化**全部来自 D17 被修好**，没有调参凑数：

| 题号 | 纯向量基线 | 混合检索 |
| --- | --- | --- |
| D17 缺课累计多少会被取消考试资格？ | 拒答，判错；引用不准确 | 答对（学籍第八条），引用准确 |
| N03 国家奖学金一年发多少钱？ | 拒答但挂了 2 个无关来源，引用不准确 | 拒答且**未挂任何来源**，不计入引用分母 |
| N01 校园内可以骑电动车吗？ | 拒答但挂无关来源 | 仍未改变：拒答仍挂 1 个无关来源 |

其余 25 条的回答结论未变（10 条措辞有差异，逐条复核后判定不变）。

### 失败案例

**D17「缺课累计多少会被取消考试资格？」——纯向量基线的典型失败，已由混合检索修复**

标准答案在《学籍管理规定》第八条（「缺课累计超过该课程教学时数三分之一者，不得参加考核，记缺考，须重修」）。纯向量检索的 Top-3 全部落在《考试纪律》与《选课规则》上，`三分之一` 在任何返回片段中都不存在——向量模型把「缺课」匹配到了语义相近的「学分」。模型拿到的上下文确实不含答案，于是按 prompt 要求拒答，并给两个无关文件附上了来源。

这条失败的价值在于**定位了瓶颈层级**：问题出在检索召回，不在生成幻觉。加入 BM25 后，「缺课」被分词保留为关键词直接命中，该片段从第 4 名升到**第 2 名**，模型随即答对并正确标注来源。

**N01「校园内可以骑电动车吗？」——尚未解决的引用幻觉**

拒答判断正确，但仍给《学籍管理规定》挂了一个来源。这说明「克制输出答案」已经学会，「克制输出引用」还没有——属于下一步要修的 prompt 约束。

### 局限

1. **评测集偏容易**：18 条直接可答题中，多数答案位于单一条文内；96.4% → 100% 的绝对提升只来自单条修复，样本量太小，不能外推成「混合检索普遍提升 4 个点」。
2. **缺少跨条推理题**：题库中没有必须拼接两条以上条文才能回答的问题，这是构造上的已知缺口，也是下一轮补题的重点。
3. **引用幻觉未根除**：混合检索后仍有 1 条（N01）为拒答挂上无关来源。
4. **切分粒度偏粗**：单个片段约 500 字，一条片段内可能包含 5～6 条条文，导致引用只能精确到文件、无法精确到「第 X 条」。
5. **BM25 依赖分词质量**：jieba 对规章里的专有词（如「学分绩点」「补退选」）分词尚可，但换到更专业的领域需要加自定义词典，否则关键词召回会退化。

### 下一步

- 切分改为按章节/条款边界（`第.条` 作分隔符），把引用粒度从「文件名」提升到「文件名 + 条号」
- 拒答时禁止输出引用，消除 N01 这类引用幻觉
- 扩充需跨条推理的难例题，重新测量基线（当前 28 条不足以体现混合检索的真实收益）
- 重排序（rerank）作为第三路加入 RRF，对比是否还有增益

---

## 四、服务化封装（第三周）

### 分层

流水线抽到 `app/rag_core.py`，命令行、评测脚本和服务端共用同一份实现，避免"评测跑的和线上跑的不是一套代码"：

```
app/rag_core.py   ← 加载/切分/向量库/Prompt/生成（唯一实现，参数不出这个文件）
    ├── rag_minimal.py     CLI：单条问答
    ├── eval/run_eval.py   评测：批量跑 28 条
    └── app/main.py        HTTP：FastAPI 包装
```

### 端点

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查，返回已加载文档、片段数、模型名、预热耗时 |
| POST | `/query` | 提问，返回回答、检索片段（含距离）、端到端耗时 |
| GET | `/docs` | FastAPI 自动生成的交互文档 |

请求体：`{"question": "考试作弊会受到什么处理？", "k": 3}`（`k` 可选，1–10，超出范围返回 422）

真实响应（取自本机实测，回答已截断）：

```json
{
  "question": "考试作弊会受到什么处理？",
  "answer": "根据现有文档，考试作弊会受到以下处理：\n1. 该课程考试成绩记为“作弊”，不予补考，须重修…【来源：考试纪律与违规处理办法.txt】…",
  "sources": [
    {"file": "考试纪律与违规处理办法.txt", "distance": 0.5646, "snippet": "第七条 有下列行为之一的，认定为考试作弊：…"},
    {"file": "考试纪律与违规处理办法.txt", "distance": 0.6305, "snippet": "第十一条 学生考试作弊受到处分的…"},
    {"file": "考试纪律与违规处理办法.txt", "distance": 0.7865, "snippet": "第一章 考场规则…"}
  ],
  "latency_ms": 995.0
}
```

`sources` 里带 `distance` 是刻意为之：出问题时能立刻区分"没检索到"和"检索到但答错"，对应第二周 D17 那类失败的定位方式。

### 三个工程决策

1. **启动预热**：`lifespan` 里建索引 + 加载 embedding 模型（本机 17.7 s），首个请求不承担初始化成本。模型缓存存在时自动切 `HF_HUB_OFFLINE=1`，避免每次启动联网校验被镜像限流。
2. **索引复用**：磁盘已有 `chroma_db` 就直接加载，不再每次重建；需要重建时删掉目录重启即可（`Chroma` 是追加语义，重复构建会产生重复片段）。
3. **同步端点**：`/query` 是同步阻塞函数，由 FastAPI 丢到线程池执行，不阻塞事件循环；当前 QPS 场景下引入异步 LLM 调用收益不大，保持代码直观优先。

### Docker

```bash
# 构建（CPU 版 torch 单独装，模型预下载进镜像）
docker build -t campus-rag:0.4 .

# 运行（密钥通过 --env-file 传入，不写进镜像）
docker run --rm -p 8000:8000 --env-file .env campus-rag:0.4

# 想切回纯向量基线对照：
docker run --rm -p 8000:8000 --env-file .env -e RETRIEVAL_MODE=vector campus-rag:0.4

curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"考试作弊会受到什么处理？"}'
```

镜像内的取舍：

| 处理 | 原因 |
| --- | --- |
| `pip install torch --index-url .../cpu` | 默认源会装 CUDA 版，镜像多 2 GB 以上且无 GPU 可用 |
| 构建期 `SentenceTransformer(...)` 预下载 | 运行期不依赖外网，`HF_ENDPOINT` 只在构建时有意义 |
| `.env` 不 COPY，运行时 `--env-file` | 密钥不进镜像层，也不进 `docker history` |
| `HEALTHCHECK` 打 `/health` | 容器编排里能区分"进程活着"和"服务可用" |

> 本机实测（Docker Desktop 29.10.2 + WSL2，D 盘安装）：
>
> | 项目 | 结果 |
> | --- | --- |
> | `docker build` | 成功，镜像 `campus-rag:0.4`，**2.98 GB**（含 rank_bm25 + jieba）|
> | 容器启动 → `/health` 可用 | 约 **15 s**（服务内预热 7.3 s）|
> | `/health` 返回 | `retrieval_mode=hybrid`，`chunks=9` |
> | `POST /query`（D17 那道题）| **717.0 ms**，3 条命中全部为 `vector+bm25`，第 2 名即《学籍管理规定》，与本地一致 |
> | 段耗时 | torch（CPU 源）约 200 MB，依赖安装约 90 s，模型预下载 27 s |

### 第五个环境坑

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| uvicorn 启动卡在 `Waiting for application startup` | 模型已缓存，但 `HuggingFaceEmbeddings` 仍会联网校验版本，镜像返回 429 后进入退避重试（53 s 起，最多 5 次） | 检测到本地已有模型缓存时设 `HF_HUB_OFFLINE=1`，直接读缓存 |

### 第六~八个环境坑（Docker 相关）

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| `docker build` 报 `registry-1.docker.io` 连不上 | 国内直连 Docker Hub 超时，且失败时会先尝试 IPv6 | 在 `~/.docker/daemon.json` 增加 `registry-mirrors`，重启引擎生效 |
| 换了镜像源仍报 `403 Forbidden` / “免费节点当前繁忙” | 免费镜像站会限流；`docker.nju.edu.cn` 对 HEAD 请求直接 403，`ensemble` 型站点高峰时限速 | 直接按路径形式拉基础镜像再打标签：`docker pull m.daocloud.io/docker.io/library/python:3.12-slim` → `docker tag ... python:3.12-slim`，之后 `docker build` 不再解析远端元数据 |
| `docker` 命令突然连不上 `dockerDesktopLinuxEngine` | Docker Desktop 的 WSL 发行版 `docker-desktop` 被停掉，只有 GUI 起来但 VM 没启动 | `wsl -d docker-desktop -- uname -m` 手动拉起发行版，再等引擎就绪；把「拉起 → 等引擎 → build」串成一条命令执行 |
| `error getting credentials - err: exec: "docker-credential-desktop": executable file not found` | 在非 Docker 终端里调用 docker CLI，`D:\Docker\resources\bin` 不在 PATH | 临时 `$env:PATH = "D:\Docker\resources\bin;" + $env:PATH`，或把该目录加进用户 PATH |

---

## 项目结构

```
.
├── app/
│   ├── rag_core.py             # 流水线唯一实现（加载/切分/向量库/Prompt/生成）
│   └── main.py                 # FastAPI：/health、/query
├── docs/                       # 3 份规章文档（UTF-8）
├── eval/
│   ├── questions.json          # 28 条评测集（问题/参考答案/来源条号）
│   ├── run_eval.py             # 批量跑评测，输出 results.csv
│   ├── results.csv             # 混合检索下的逐条结果 + 人工二元判定
│   ├── results_vector_baseline.csv  # 纯向量基线的判定（A/B 对照用）
│   ├── compare_retrieval.py    # 检索层 A/B：命中@1/3/5，不调 LLM
│   ├── retrieval_compare.csv   # 逐条两路名次对照
│   └── summarize.py            # 统计两个比率，含口径说明
├── rag_minimal.py              # CLI 入口，单条问答
├── requirements.txt            # 运行依赖（torch 由 Dockerfile 单独装 CPU 版）
├── Dockerfile                  # 镜像构建（含模型预下载）
├── .dockerignore
├── chroma_db/                  # 向量库（运行时生成，已 gitignore）
└── .env                        # DEEPSEEK_API_KEY（已 gitignore）
```
