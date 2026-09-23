# 基于 RAG 的网页端课程资料智能问答系统

一个可运行的课程 RAG 原型：FastAPI 提供课程、问答、资料上传和索引接口；响应式网页负责课程选择、聊天交互以及引用原文展示；底层使用 LlamaIndex 与 FAISS。

当前版本支持：

- PDF、PPTX、TXT、Markdown 解析，保留 PDF 页码与 PPTX 幻灯片编号；
- PPTX 可提取标题、正文、表格和演讲者备注，图片型页面标记为待 OCR；
- LlamaIndex 文档切分与 FAISS 稠密向量检索；
- FAISS 索引本地持久化和重新加载；
- 回答附带文件名、页码、相关度和原文；
- 没有充分资料依据时明确拒答；
- 网页上传资料，上传后自动重建索引；
- 可选的兼容聊天模型接口；
- 桌面端和移动端响应式网页。
- 新建课程知识库，并按教师、学期筛选课程；
- SQLite 持久化会话、消息和“有帮助/没帮助”反馈；
- 恢复历史会话并在同一会话中连续追问；
- 10 题批量评测，统计可回答判断、来源命中与正确拒答；
- 在字符哈希基线和 BGE 中文神经 Embedding 之间切换。
- 远程模型 API 流式回答，网页逐段显示生成内容；
- 临时错误有限重试，并记录耗时、Token 和重试次数；
- 提供用量汇总接口，为服务商成本与延迟对比提供数据。
- 可配置每分钟请求上限和每日 Token 预算，超限时不再调用付费 API；
- 已导入 37 页真实《数字信号处理》资料，并建立 33 题检索评测集。
- 可选远程视觉 OCR 可识别图片型 PPTX 和扫描 PDF，仍保留本地视觉服务扩展点；
- 回答引用可直接打开原始资料，PDF 自动定位到对应页。
- 管理员可查看每份资料的页数、片段数、OCR 状态和索引时间，并可单独重新解析或删除；
- 提供隔离的 Hash/BGE Embedding 对比命令，不覆盖生产 FAISS 索引。
- 可选中文 Cross-Encoder 对 FAISS 候选结果二次排序；
- 管理员登录保护课程与资料变更，资料支持待审核、通过和驳回状态；
- 上传、OCR 和索引支持后台队列，网页实时显示任务进度；
- 真实检索评测扩展为 45 题，并按定义、公式、图表分类统计。
- 多用户角色、课程级权限和 SQLite 操作审计日志；
- 自动识别 PDF/PPTX 中的公式和图表，并在资料卡片、引用和视觉元素接口中展示。
- 复杂公式结构化还原为原式、LaTeX、MathML、变量和置信度，并保留 PPTX Office Math 来源。
- PPTX 图表提取标题、类型、分类、系列、数值、极值和趋势语义，支持 Agent 检索。
- 基于 LangChain `create_agent` 的课程 Agent，可自主调用课程检索、视觉解析、学习进度和复习计划工具。
- 按掌握度生成并保存间隔复习计划，支持学习进度和下一次复习时间追踪。

## 启动完整网页系统

环境要求：Python 3.10+、Node.js 22.13+。

终端一，启动后端：

```powershell
cd "D:\RAG\backend"
..\.venv\Scripts\python.exe -m uvicorn app.api:app --reload
```

后端接口文档：`http://127.0.0.1:8000/docs`

终端二，启动网页：

```powershell
cd "D:\RAG\frontend"
npm.cmd run dev
```

使用开发服务器输出的本地地址打开网页。

## 命令行演示

```powershell
cd "D:\RAG\backend"
..\.venv\Scripts\python.exe -m app.cli --rebuild --question "什么是涌现能力？"
..\.venv\Scripts\python.exe -m app.cli --question "考试题型有哪些？"
```

`--rebuild` 从资料重建并保存索引；省略时从 `backend/index/demo_course` 加载已有索引。

## 使用自己的课程资料

网页中选择课程后点击“添加课程资料”，可以上传 PDF、PPTX、TXT 或 Markdown。PPTX 按幻灯片提取标题、正文、表格和演讲者备注；纯图片/图表页会进入索引并显示“需要 OCR 或视觉模型识别”。旧版 `.ppt` 需先在 PowerPoint 中另存为 `.pptx`。也可以使用命令行：

```powershell
..\.venv\Scripts\python.exe -m app.cli `
  --data "D:\课程资料\人工智能导论" `
  --index "index\人工智能导论" `
  --rebuild `
  --question "Transformer 的核心结构是什么？"
```

## 配置大模型 API

当前版本不在本地进程中加载大模型，回答生成默认使用远程 OpenAI 兼容 API。复制模板并填写 `backend/.env`，后端会自动读取；不要把密钥提交到 Git：

```powershell
cd "D:\RAG\backend"
Copy-Item .env.example .env
notepad .env
```

至少替换 `LLM_API_URL`、`LLM_API_KEY`、`LLM_MODEL` 三个占位值，然后重启后端。`/api/health` 中 `generation.configured` 为 `true` 表示配置已生效。系统不会把 `.env.example` 的示例占位值误判为有效配置。

缺少任意一个必要变量时，课程资料仍可上传和建立 FAISS 索引，但问答接口会返回“尚未配置大模型 API”，不会悄悄改用本地模型或原文拼接。

### 预留的本地模型接口

后续如需接入 Ollama、vLLM 等本地推理服务，只要它提供 OpenAI 兼容的 Chat Completions 接口，即可切换：

```powershell
$env:LLM_PROVIDER="local"
$env:LOCAL_LLM_API_URL="http://127.0.0.1:11434/v1/chat/completions"
$env:LOCAL_LLM_MODEL="本地模型名称"
$env:LOCAL_LLM_API_KEY="local"  # 服务不校验密钥时可省略
```

远程与本地模式共用同一个生成接口、RAG 提示词和引用约束，不需要修改检索、数据库、FastAPI 或网页代码。

### 可选：图片 OCR

OCR 默认关闭，不会在上传资料时产生视觉模型费用。需要识别图片型 PPTX 或扫描 PDF 时，在 `.env` 中设置：

```env
OCR_ENABLED=true
OCR_PROVIDER=remote
OCR_API_URL=https://兼容接口地址/v1/chat/completions
OCR_API_KEY=你的密钥
OCR_MODEL=支持图片输入的模型名称
```

重新上传资料或点击“重新建立索引”后，系统才会调用视觉 API。后续本地视觉模型可以通过 `LOCAL_OCR_API_URL` 和 `LOCAL_OCR_MODEL` 接入。

## 流式回答与用量

- `POST /api/chat/stream` 使用 SSE 返回 `sources`、`delta`、`done` 或 `error` 事件；
- `done` 事件包含模型、请求耗时、Token 用量和重试次数；
- `GET /api/metrics/usage` 汇总已保存问答的请求数、Token、平均延迟和重试次数；
- 只对 HTTP 429、5xx 和临时网络故障重试，401 等永久错误不会重复请求。
- `RAG_RATE_LIMIT_PER_MINUTE` 和 `RAG_DAILY_TOKEN_BUDGET` 均设为 `0` 时关闭对应限制。

## 可选：启用中文神经 Embedding

离线字符哈希向量是默认方案，不下载模型也能运行。要使用 LlamaIndex 的 Hugging Face 接口和 `BAAI/bge-small-zh-v1.5`：

```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install -r requirements-neural.txt
$env:RAG_EMBEDDING_PROVIDER="huggingface"
$env:RAG_EMBEDDING_MODEL="BAAI/bge-small-zh-v1.5"
..\.venv\Scripts\python.exe -m app.cli --rebuild --question "什么是涌现能力？"
```

模型默认缓存到 `backend/runtime/model_cache`。Embedding 改变后必须重新建立 FAISS 索引。

### Hash 与 BGE 对比实验

以下命令会在内存中为两种 Embedding 分别建立临时索引，不会覆盖网页正在使用的生产索引：

```powershell
cd D:\RAG\backend
..\.venv\Scripts\python.exe -m app.embedding_benchmark `
  --providers hash,huggingface `
  --course digital_signal_processing `
  --cases evaluation\digital_signal_processing_questions.json `
  --output evaluation\embedding_comparison_report.json `
  --top-k 5
```

33 题实测：Hash 页码命中率 81.82%、MRR 0.6778；BGE 页码命中率 87.88%、MRR 0.6712。BGE 改善页码召回，但当前排序首位质量没有同步提高，应结合更多问题再决定生产默认值。

### 启用 Cross-Encoder 重排序

安装神经模型依赖后，在 `backend/.env` 中配置：

```env
RAG_RERANKER_PROVIDER=cross-encoder
RAG_RERANKER_MODEL=BAAI/bge-reranker-base
RAG_RERANK_CANDIDATES=12
RAG_MODEL_CACHE=runtime/model_cache
```

FAISS 先召回 12 个候选片段，Cross-Encoder 再按“问题—片段”相关性打分并返回 Top-K。重排序不改变向量索引，因此启用或关闭时无需重建 FAISS。模型首次启用时下载到 `backend/runtime/model_cache`。

45 题真实资料评测中，Hash 基线的页码 Top-5 命中率为 80.00%、MRR 为 0.6544；加入 `BAAI/bge-reranker-base` 后分别提高到 93.33% 和 0.8359，关键词命中率由 75.56% 提高到 86.67%。完整结果见 `backend/evaluation/digital_signal_processing_phase9_report.json` 和 `backend/evaluation/digital_signal_processing_reranked_report.json`。

## 管理员、审核与后台任务

在 `backend/.env` 设置 `RAG_ADMIN_PASSWORD` 后，网页会显示管理员登录框。登录成功后才可新建课程、上传或删除资料、重建索引及修改审核状态。建议同时设置随机的 `RAG_ADMIN_TOKEN_SECRET`；登录令牌默认有效 8 小时。

上传与重建使用后台任务接口：

- `POST /api/courses/{course_id}/documents/async`
- `POST /api/courses/{course_id}/reindex/async`
- `POST /api/courses/{course_id}/documents/{filename}/reindex/async`
- `GET /api/tasks/{task_id}`

网页会轮询任务状态并显示解析、OCR、向量化和持久化进度。后台队列保存在当前后端进程内；服务重启后历史任务状态不会保留。

## LangChain Agent 与复习计划

网页中的“LangChain Agent”模式会在当前用户的课程权限范围内自主选择工具：

- `search_course_materials`：检索课程原文并保留文件名、页码和相关度；
- `inspect_document_visuals`：读取结构化公式和 PPT 图表语义；
- `get_learning_progress`：读取当前用户的掌握度和下一次复习日期；
- `create_review_plan`：根据主题、掌握度和每日时长生成间隔复习计划。

也可以直接调用 `POST /api/agent/run`、`GET/POST /api/courses/{course_id}/progress` 和
`GET/POST /api/courses/{course_id}/review-plan`。Agent 使用与普通问答相同的
`LLM_API_URL`、`LLM_API_KEY`、`LLM_MODEL`，模型需要支持 OpenAI 兼容的 tool calling。

## 运行评测

```powershell
cd backend
..\.venv\Scripts\python.exe -m app.evaluation `
  --course demo_course `
  --cases evaluation\demo_questions.json `
  --output evaluation_report.json
```

演示资料当前结果：可回答判断 100%、来源命中 100%、答案关键词命中 100%、正确拒答 100%。这只是演示集基线，导入真实课程 PDF 后应重新评测。

不配置模型密钥也可以运行真实资料的检索评测，不会产生 API 费用：

```powershell
cd backend
..\.venv\Scripts\python.exe -m app.evaluation `
  --mode retrieval `
  --course digital_signal_processing `
  --cases evaluation\digital_signal_processing_questions.json `
  --output evaluation\digital_signal_processing_report.json `
  --top-k 5
```

当前字符哈希基线在 45 题真实资料集上的结果：来源命中率 100%、页码命中率 80.00%、检索关键词命中率 75.56%、MRR 0.6544。启用 Cross-Encoder 后页码命中率为 93.33%、关键词命中率为 86.67%、MRR 为 0.8359。该结果只衡量检索，不代表大模型最终答案准确率。

## 验证

后端：

```powershell
cd backend
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
..\.venv\Scripts\python.exe -m pytest -q
```

前端：

```powershell
cd frontend
npm.cmd test
```

## 项目资料

- [需求说明](docs/requirements.md)
- [系统设计](docs/system_design.md)
- [第一阶段汇报](docs/weekly_report.md)
- [第二阶段汇报](docs/phase2_report.md)
- [第三阶段汇报](docs/phase3_report.md)
- [第四阶段汇报](docs/phase4_report.md)
- [第五阶段汇报](docs/phase5_report.md)
- [第六阶段汇报](docs/phase6_report.md)
- [第七阶段汇报](docs/phase7_report.md)
- [第八阶段汇报](docs/phase8_report.md)
- [第九阶段汇报](docs/phase9_report.md)
- [第十阶段汇报](docs/phase10_report.md)
- [第十一阶段汇报](docs/phase11_report.md)
- [测试问题与记录表](docs/test_questions.md)

当前默认 Embedding 是可重复的中文字符哈希稠密向量，也已提供 BGE 中文神经 Embedding 接口。Agent、公式结构化还原和图表语义理解已纳入当前版本。
