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

## 启动完整网页系统

环境要求：Python 3.10+、Node.js 22.13+。

终端一，启动后端：

```powershell
cd "C:\Users\Max\OneDrive\Documents\RAG\backend"
..\.venv\Scripts\python.exe -m uvicorn app.api:app --reload
```

后端接口文档：`http://127.0.0.1:8000/docs`

终端二，启动网页：

```powershell
cd "C:\Users\Max\OneDrive\Documents\RAG\frontend"
npm.cmd run dev
```

使用开发服务器输出的本地地址打开网页。

## 命令行演示

```powershell
cd "C:\Users\Max\OneDrive\Documents\RAG\backend"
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

当前版本不在本地进程中加载大模型，回答生成默认使用远程 OpenAI 兼容 API。不要把密钥写进代码或提交到 Git：

```powershell
$env:LLM_PROVIDER="remote"
$env:LLM_API_URL="兼容 chat-completions 的接口地址"
$env:LLM_API_KEY="你的密钥"
$env:LLM_MODEL="模型名称"
$env:LLM_TIMEOUT_SECONDS="45"
$env:LLM_MAX_RETRIES="2"
$env:RAG_RATE_LIMIT_PER_MINUTE="20"
$env:RAG_DAILY_TOKEN_BUDGET="200000"
```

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

当前字符哈希基线在 33 题真实资料集上的结果：来源命中率 100%、页码命中率 90.91%、检索关键词命中率 84.85%、MRR 0.6919。该结果只衡量检索，不代表大模型最终答案准确率。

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
- [测试问题与记录表](docs/test_questions.md)

当前默认 Embedding 是可重复的中文字符哈希稠密向量，也已提供 BGE 中文神经 Embedding 接口。Agent 仍不在当前版本范围内。
