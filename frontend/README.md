# 课程智答网页端

课程资料 RAG 系统的响应式网页界面，使用 Next.js 兼容的 vinext 构建。

## 本地启动

先在另一个终端启动 FastAPI：

```powershell
cd "C:\Users\Max\OneDrive\Documents\RAG\backend"
..\.venv\Scripts\python.exe -m uvicorn app.api:app --reload
```

再启动网页：

```powershell
cd "C:\Users\Max\OneDrive\Documents\RAG\frontend"
npm.cmd run dev
```

网页默认访问 `http://127.0.0.1:8000`。需要修改时，将 `.env.example` 复制为 `.env.local` 并调整 `NEXT_PUBLIC_API_URL`。

## 已实现

- 课程列表与索引状态；
- 基于课程资料的自然语言问答；
- 文件名、页码、相关度和原文依据；
- 无依据回答提示；
- PDF/TXT/Markdown 上传；
- FAISS 索引重建；
- 后端在线状态；
- 桌面和移动端响应式布局。

## 验证

```powershell
npm.cmd test
```
