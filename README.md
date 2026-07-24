# 基于 RAG 的网页端课程资料智能问答系统

一个可运行的课程 RAG 原型：FastAPI 提供课程、问答、资料上传和索引接口；响应式网页负责课程选择、聊天交互以及引用原文展示；底层使用 LlamaIndex 与 FAISS。

当前版本支持：

- PDF、TXT、Markdown 解析和 PDF 页码保留；
- LlamaIndex 文档切分与 FAISS 稠密向量检索；
- FAISS 索引本地持久化和重新加载；
- 回答附带文件名、页码、相关度和原文；
- 没有充分资料依据时明确拒答；
- 网页上传资料，上传后自动重建索引；
- 可选的兼容聊天模型接口；
- 桌面端和移动端响应式网页。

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

网页中选择课程后点击“添加课程资料”，可以上传 PDF、TXT 或 Markdown。也可以使用命令行：

```powershell
..\.venv\Scripts\python.exe -m app.cli `
  --data "D:\课程资料\人工智能导论" `
  --index "index\人工智能导论" `
  --rebuild `
  --question "Transformer 的核心结构是什么？"
```

## 可选：接入大模型

不要把密钥写进代码或提交到 Git：

```powershell
$env:LLM_API_URL="兼容 chat-completions 的接口地址"
$env:LLM_API_KEY="你的密钥"
$env:LLM_MODEL="模型名称"
```

缺少任意一个变量时，系统自动使用离线原文摘录模式。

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
- [测试问题与记录表](docs/test_questions.md)

当前离线 Embedding 是可重复的中文字符哈希稠密向量。后续可通过 LlamaIndex 的统一接口替换为中文神经 Embedding；Agent 不在当前版本范围内。
