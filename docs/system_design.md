# 系统设计

## 1. 总体架构

```mermaid
flowchart TD
    U["学生响应式网页端"] --> API["FastAPI REST API"]
    A["管理员资料上传"] --> API
    API --> S["课程服务 CourseService"]
    S --> R["RAG 问答服务"]
    D["PDF / TXT / Markdown"] --> P["解析并保留页码"]
    P --> C["LlamaIndex SentenceSplitter"]
    C --> E["中文字符哈希稠密 Embedding"]
    E --> V["LlamaIndex + FAISS IndexFlatIP"]
    R --> V
    V --> K["Top-K 相关片段"]
    K --> G{"是否配置模型接口"}
    G -->|是| L["大模型依据片段生成"]
    G -->|否| X["离线原文摘录"]
    L --> O["回答 + 文件名 + 页码 + 原文"]
    X --> O
    O --> API
```

## 2. 处理流程

1. `documents.py` 读取资料，PDF 按真实页面提取文本。
2. LlamaIndex `SentenceSplitter` 在页面文档上重叠切分，节点继承文件名和页码。
3. `embeddings.py` 将中英文 2～4 字符 n-gram 转换为固定维度、L2 归一化的稠密向量。
4. LlamaIndex `VectorStoreIndex` 将向量写入 FAISS `IndexFlatIP`。
5. 查询时按课程加载对应索引，召回 Top-K 节点。
6. 低于阈值时拒答；否则调用可选模型或输出相关原文。
7. `StorageContext.persist()` 保存 FAISS、文档和索引状态。
8. FastAPI 将答案和来源转换成 JSON，网页展示引用卡片。
9. 上传资料后，课程服务重新解析该课程并更新 FAISS 索引。

## 3. 技术选择

| 模块 | 当前实现 | 后续目标 |
|---|---|---|
| 文档解析 | PyMuPDF | 增加 PPT、OCR、公式处理 |
| 文本切分 | LlamaIndex SentenceSplitter | 按标题和章节优化 |
| 文本向量 | 字符哈希稠密 Embedding | 对比中文神经 Embedding |
| 向量存储 | LlamaIndex + FAISS | 多用户阶段迁移 pgvector |
| 回答生成 | 离线摘录/兼容模型接口 | 可配置模型与流式输出 |
| 后端接口 | FastAPI | 权限、任务队列和部署 |
| 前端 | Next.js/vinext | 会话、反馈和资料管理 |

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
POST /api/chat
POST /api/courses/{id}/documents
POST /api/courses/{id}/reindex
```

`POST /api/chat` 返回 `answer`、`grounded` 和 `sources`。网页通过 CORS 访问 API；上传资料后服务自动重建对应课程索引。

## 6. 当前部署边界

前端已经能够构建为 Cloudflare Worker 兼容产物；FastAPI、FAISS 索引和课程原始文件目前保留在本地。完整线上版本需要为 Python 服务和文件存储选择独立运行环境，并将网页的 `NEXT_PUBLIC_API_URL` 指向该 HTTPS 地址。
