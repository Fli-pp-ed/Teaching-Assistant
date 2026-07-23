# 系统设计

## 1. 总体架构

```mermaid
flowchart TD
    U["学生网页端（下一阶段）"] --> API["FastAPI 接口（下一阶段）"]
    A["管理员上传（下一阶段）"] --> API
    API --> R["RAG 问答服务"]
    D["PDF / TXT / Markdown"] --> P["解析并保留页码"]
    P --> C["清洗与重叠切分"]
    C --> V["字符 TF-IDF 向量索引"]
    R --> V
    V --> K["Top-K 相关片段"]
    K --> G{"是否配置模型接口"}
    G -->|是| L["大模型依据片段生成"]
    G -->|否| E["离线原文摘录"]
    L --> O["回答 + 文件名 + 页码"]
    E --> O
    O --> API
```

## 2. 当前处理流程

1. `documents.py` 读取资料；PDF 按真实页面提取文本。
2. `splitter.py` 在每一页内部切分，避免引用页码丢失。
3. `rag.py` 将中英文文本转换成 2～4 字符 n-gram TF-IDF 向量。
4. 查询与文档向量计算余弦相似度，返回 Top-K 片段。
5. 低于阈值时拒答；否则调用可选生成器或输出相关原文。
6. CLI 始终显示引用文件、页码、相关度和原文片段。

## 3. 技术选择

| 模块 | 本周实现 | 后续目标 |
|---|---|---|
| 文档解析 | PyMuPDF | 增加 PPT、OCR、公式处理 |
| 文本向量 | 字符 TF-IDF | 对比中文 Embedding 模型 |
| 向量存储 | 内存索引 | PostgreSQL + pgvector |
| 回答生成 | 离线摘录/兼容模型接口 | 可配置模型与流式输出 |
| 服务接口 | CLI | FastAPI |
| 前端 | 未实现 | Vue 3 或 Next.js |

选择字符 TF-IDF 作为第一周基线，是因为它无需下载模型、适合中文短语检索、结果透明，能够建立后续 Embedding 实验的对照组。它不是最终检索方案。

## 4. 关键数据结构

每个文档片段至少保留：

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

真实网页版本检索时，应先按课程、教师和学期过滤，再进行向量相似度检索。

## 5. 后续 API 草案

```text
GET  /api/courses
POST /api/documents/upload
POST /api/documents/index
POST /api/chat
GET  /api/documents/{id}
```

`POST /api/chat` 返回 `answer`、`grounded` 和 `sources`。Agent 只在基础 RAG 的检索准确率与引用可靠性达到要求后考虑。
