# 系统设计

## 1. 总体架构

```mermaid
flowchart TD
    U["学生响应式网页端"] --> API["FastAPI REST API"]
    A["管理员资料上传"] --> API
    API --> S["课程服务 CourseService"]
    S --> R["RAG 问答服务"]
    D["PDF / PPTX / TXT / Markdown"] --> P["解析并保留页码或幻灯片编号"]
    P --> C["LlamaIndex SentenceSplitter"]
    C --> E{"Embedding 配置"}
    E --> H["离线字符哈希"]
    E --> B["BGE 中文神经模型"]
    H --> V["LlamaIndex + FAISS IndexFlatIP"]
    B --> V
    R --> V
    V --> K["Top-K 相关片段"]
    K --> G{"统一生成接口"}
    G -->|默认| L["远程大模型 API"]
    G -->|预留| X["本地 OpenAI 兼容服务"]
    L --> O["回答 + 文件名 + 页码 + 原文"]
    X --> O
    O --> API
    API --> DB["SQLite 会话、消息与反馈"]
```

## 2. 处理流程

1. `documents.py` 读取资料：PDF 按真实页面提取文本；PPTX 按幻灯片提取标题、正文、表格和备注，并标记图片型页面。
2. LlamaIndex `SentenceSplitter` 在页面文档上重叠切分，节点继承文件名和页码。
3. `embeddings.py` 默认使用字符哈希稠密向量，也可切换到 BGE 中文神经 Embedding。
4. LlamaIndex `VectorStoreIndex` 将向量写入 FAISS `IndexFlatIP`。
5. 查询时按课程加载对应索引，召回 Top-K 节点。
6. 低于阈值时拒答；否则通过统一接口调用远程模型 API，并强制引用资料编号。
7. `StorageContext.persist()` 保存 FAISS、文档和索引状态。
8. FastAPI 通过 SSE 依次发送引用、回答增量和生成指标，网页实时展示。
9. 上传资料后，课程服务重新解析该课程并更新 FAISS 索引。
10. `activity_store.py` 使用 SQLite 持久化会话、消息、引用和用户反馈，并在调用模型前检查请求频率与每日 Token 预算。

## 3. 技术选择

| 模块 | 当前实现 | 后续目标 |
|---|---|---|
| 文档解析 | PyMuPDF + python-pptx | 增加图片 OCR、公式处理与旧版 PPT 转换服务 |
| 文本切分 | LlamaIndex SentenceSplitter | 按标题和章节优化 |
| 文本向量 | 字符哈希 / BGE 可切换 | 使用真实课程集做对照实验 |
| 向量存储 | LlamaIndex + FAISS | 多用户阶段迁移 pgvector |
| 回答生成 | 远程 API 默认、本地接口预留 | 多供应商真实质量与成本对比 |
| 后端接口 | FastAPI + SQLite | 权限、任务队列和部署 |
| 前端 | Next.js/vinext | 登录与文档预览 |

## 4. 关键数据结构

```json
{
  "id": "稳定片段编号",
  "source": "chapter_2.pdf",
  "page": 18,
  "text": "涌现能力是指……",
  "metadata": {
    "course": "人工智能导论",
    "teacher": "张老师",
    "semester": "2025-2026-1"
  }
}
```

## 5. 已实现 API

```text
GET  /api/health
GET  /api/courses
POST /api/courses
GET  /api/courses/{id}/documents
POST /api/chat
POST /api/chat/stream
POST /api/courses/{id}/documents
POST /api/courses/{id}/reindex
GET  /api/conversations
GET  /api/conversations/{id}
POST /api/feedback
GET  /api/metrics/usage
```

`POST /api/chat` 提供普通 JSON 响应；网页默认使用 `POST /api/chat/stream` 的 SSE 响应。每次回答会保存引用、模型、延迟、Token 和重试次数；上传资料后服务自动重建对应课程索引。

## 6. 当前部署边界

前端已经能够构建为 Cloudflare Worker 兼容产物；FastAPI、FAISS 索引和课程原始文件目前保留在本地。完整线上版本需要为 Python 服务和文件存储选择独立运行环境，并将网页的 `NEXT_PUBLIC_API_URL` 指向该 HTTPS 地址。
