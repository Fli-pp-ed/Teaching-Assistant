# 基于 RAG 的网页端课程资料智能问答系统

本仓库当前完成了第一周最小原型：读取 PDF/TXT/Markdown 课程资料、保留文件名和页码、切分文本、建立中文字符 TF-IDF 向量索引、检索相关片段，并返回带来源的回答。

当前版本优先保证“可运行、可解释、可演示”：

- 不配置模型接口：使用相关原文生成离线回答；
- 配置兼容的聊天模型接口：将检索片段交给模型组织回答；
- 检索不到足够依据：明确拒绝回答；
- PDF 引用保留真实页码。

## 快速运行

环境要求：Python 3.9 或更高版本。

```powershell
cd backend
python -m pip install -r requirements.txt
python -m app.cli --question "什么是涌现能力？"
python -m app.cli --question "考试题型有哪些？"
```

进入连续提问模式：

```powershell
cd backend
python -m app.cli
```

使用自己的课程资料时，将 PDF、TXT 或 Markdown 文件放入一个目录：

```powershell
python -m app.cli --data "D:\课程资料\人工智能导论" --question "Transformer 的核心结构是什么？"
```

## 可选：接入大模型

模型服务需要提供 chat-completions 兼容接口。不要把密钥写进代码或提交到 Git：

```powershell
$env:LLM_API_URL="你的接口地址"
$env:LLM_API_KEY="你的密钥"
$env:LLM_MODEL="模型名称"
python -m app.cli --question "监督学习和无监督学习有什么区别？"
```

缺少任意一个变量时，程序自动使用离线原文摘录模式。

## 运行测试

```powershell
cd backend
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
python -m pytest -q
```

测试覆盖文本解析、PDF 页码、文本切分、中文检索、来源引用、大模型适配和无答案拒答。

## 项目资料

- [需求说明](docs/requirements.md)
- [系统设计](docs/system_design.md)
- [本周汇报](docs/weekly_report.md)
- [测试问题与记录表](docs/test_questions.md)

下一阶段是将当前 `CourseRAG` 服务封装成 FastAPI，并连接网页问答页面；Agent 不在第一版范围内。
