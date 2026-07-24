"use client";

import {
  ChangeEvent,
  FormEvent,
  KeyboardEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

type Course = {
  id: string;
  name: string;
  teacher: string;
  semester: string;
  description: string;
  document_count: number;
  indexed: boolean;
};

type Source = {
  file_name: string;
  page: number;
  excerpt: string;
  score: number;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  grounded?: boolean;
  sources?: Source[];
};

const API_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ??
  "http://127.0.0.1:8000";

const suggestions = [
  "什么是涌现能力？",
  "监督学习和无监督学习有什么区别？",
  "期末考试有哪些题型？",
];

function createId() {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function CourseAssistant() {
  const [courses, setCourses] = useState<Course[]>([]);
  const [courseId, setCourseId] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [apiStatus, setApiStatus] = useState<"loading" | "online" | "offline">(
    "loading",
  );
  const [notice, setNotice] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const conversationEnd = useRef<HTMLDivElement>(null);

  const selectedCourse = useMemo(
    () => courses.find((course) => course.id === courseId),
    [courseId, courses],
  );

  useEffect(() => {
    loadCourses();
  }, []);

  useEffect(() => {
    conversationEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function loadCourses(preferredCourse?: string) {
    try {
      const response = await fetch(`${API_URL}/api/courses`);
      if (!response.ok) throw new Error("课程列表加载失败");
      const data: Course[] = await response.json();
      setCourses(data);
      setCourseId((current) => preferredCourse ?? current ?? data[0]?.id ?? "");
      if (!courseId && data[0]) setCourseId(data[0].id);
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  }

  async function ask(rawQuestion?: string) {
    const content = (rawQuestion ?? question).trim();
    if (!content || !courseId || loading) return;

    const userMessage: Message = {
      id: createId(),
      role: "user",
      content,
    };
    setMessages((current) => [...current, userMessage]);
    setQuestion("");
    setLoading(true);
    setNotice("");

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          course_id: courseId,
          question: content,
          top_k: 3,
        }),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.detail ?? "问答请求失败");
      }
      const data = await response.json();
      setMessages((current) => [
        ...current,
        {
          id: createId(),
          role: "assistant",
          content: data.answer,
          grounded: data.grounded,
          sources: data.sources,
        },
      ]);
      setApiStatus("online");
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          id: createId(),
          role: "assistant",
          content:
            error instanceof Error
              ? `暂时无法连接课程知识库：${error.message}`
              : "暂时无法连接课程知识库。",
          grounded: false,
          sources: [],
        },
      ]);
      setApiStatus("offline");
    } finally {
      setLoading(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    ask();
  }

  function handleComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      ask();
    }
  }

  async function uploadDocument(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file || !courseId) return;
    setUploading(true);
    setNotice("");
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch(
        `${API_URL}/api/courses/${courseId}/documents`,
        { method: "POST", body: form },
      );
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "上传失败");
      await loadCourses(courseId);
      setNotice(`“${file.name}”已入库，FAISS 索引已更新。`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "资料上传失败。");
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function rebuildIndex() {
    if (!courseId || uploading) return;
    setUploading(true);
    setNotice("");
    try {
      const response = await fetch(
        `${API_URL}/api/courses/${courseId}/reindex`,
        { method: "POST" },
      );
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "索引重建失败");
      await loadCourses(courseId);
      setNotice("LlamaIndex + FAISS 索引已重新建立。");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "索引重建失败。");
    } finally {
      setUploading(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#main-chat" aria-label="课程智答首页">
          <span className="brand-mark" aria-hidden="true">
            知
          </span>
          <span>
            <strong>课程智答</strong>
            <small>Course RAG Studio</small>
          </span>
        </a>
        <div className="system-status" aria-live="polite">
          <span className={`status-dot ${apiStatus}`} aria-hidden="true" />
          {apiStatus === "online"
            ? "知识库在线"
            : apiStatus === "offline"
              ? "后端未连接"
              : "正在连接"}
        </div>
      </header>

      <div className="workspace">
        <aside className="course-panel" aria-label="课程资料">
          <div className="panel-heading">
            <span className="eyebrow">当前知识空间</span>
            <h1>把课程资料变成可追溯的答案</h1>
            <p>每条回答都回到课件、页码和原文，而不是依赖模型猜测。</p>
          </div>

          <label className="field-label" htmlFor="course-select">
            选择课程
          </label>
          <div className="select-wrap">
            <select
              id="course-select"
              value={courseId}
              onChange={(event) => {
                setCourseId(event.target.value);
                setMessages([]);
                setNotice("");
              }}
              disabled={!courses.length}
            >
              {!courses.length && <option>等待课程数据</option>}
              {courses.map((course) => (
                <option key={course.id} value={course.id}>
                  {course.name}
                </option>
              ))}
            </select>
          </div>

          <section className="course-card">
            <div className="course-card-top">
              <span className="course-symbol" aria-hidden="true">
                AI
              </span>
              <span className={`index-badge ${selectedCourse?.indexed ? "ready" : ""}`}>
                {selectedCourse?.indexed ? "索引就绪" : "等待索引"}
              </span>
            </div>
            <h2>{selectedCourse?.name ?? "正在读取课程"}</h2>
            <p>{selectedCourse?.description ?? "请先启动 FastAPI 服务。"}</p>
            <dl className="course-meta">
              <div>
                <dt>教师</dt>
                <dd>{selectedCourse?.teacher ?? "—"}</dd>
              </div>
              <div>
                <dt>学期</dt>
                <dd>{selectedCourse?.semester ?? "—"}</dd>
              </div>
              <div>
                <dt>资料</dt>
                <dd>{selectedCourse?.document_count ?? 0} 份</dd>
              </div>
            </dl>
          </section>

          <div className="knowledge-actions">
            <input
              ref={fileInput}
              type="file"
              accept=".pdf,.txt,.md"
              onChange={uploadDocument}
              hidden
            />
            <button
              className="primary-action"
              type="button"
              onClick={() => fileInput.current?.click()}
              disabled={!courseId || uploading || apiStatus !== "online"}
            >
              <span aria-hidden="true">＋</span>
              {uploading ? "正在处理资料" : "添加课程资料"}
            </button>
            <button
              className="secondary-action"
              type="button"
              onClick={rebuildIndex}
              disabled={!courseId || uploading || apiStatus !== "online"}
            >
              重新建立索引
            </button>
          </div>
          {notice && <p className="notice">{notice}</p>}

          <div className="pipeline-note">
            <span className="pipeline-icon" aria-hidden="true">
              3
            </span>
            <div>
              <strong>可验证的 RAG 流程</strong>
              <p>文档切分 · 稠密向量 · FAISS 检索</p>
            </div>
          </div>
        </aside>

        <section className="chat-panel" id="main-chat" aria-label="课程问答">
          <div className="chat-heading">
            <div>
              <span className="eyebrow">基于所选课程资料</span>
              <h2>{selectedCourse?.name ?? "课程问答"}</h2>
            </div>
            {messages.length > 0 && (
              <button
                className="clear-button"
                type="button"
                onClick={() => setMessages([])}
              >
                清空对话
              </button>
            )}
          </div>

          <div className={`conversation ${messages.length ? "active" : ""}`}>
            {!messages.length ? (
              <div className="welcome-state">
                <div className="answer-orbit" aria-hidden="true">
                  <span>R</span>
                  <i />
                </div>
                <span className="eyebrow">从一条课程问题开始</span>
                <h2>今天想弄懂什么？</h2>
                <p>
                  我会先检索课程知识库，再根据找到的原文回答。资料不足时，我会明确告诉你。
                </p>
                <div className="suggestions">
                  {suggestions.map((suggestion) => (
                    <button
                      type="button"
                      key={suggestion}
                      onClick={() => ask(suggestion)}
                      disabled={!courseId || apiStatus !== "online"}
                    >
                      <span>{suggestion}</span>
                      <b aria-hidden="true">↗</b>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="message-list" aria-live="polite">
                {messages.map((message) => (
                  <article
                    className={`message ${message.role}`}
                    key={message.id}
                  >
                    <div className="avatar" aria-hidden="true">
                      {message.role === "user" ? "你" : "知"}
                    </div>
                    <div className="message-body">
                      <span className="message-author">
                        {message.role === "user" ? "我的问题" : "课程智答"}
                      </span>
                      <p>{message.content}</p>
                      {message.role === "assistant" && (
                        <div className="evidence">
                          <div className="evidence-heading">
                            <span
                              className={`evidence-mark ${message.grounded ? "grounded" : ""}`}
                              aria-hidden="true"
                            >
                              {message.grounded ? "✓" : "!"}
                            </span>
                            <strong>
                              {message.grounded
                                ? `${message.sources?.length ?? 0} 条资料依据`
                                : "未找到充分依据"}
                            </strong>
                          </div>
                          {message.sources?.map((source, index) => (
                            <details className="source-card" key={`${message.id}-${index}`}>
                              <summary>
                                <span className="file-mark" aria-hidden="true">
                                  文
                                </span>
                                <span>
                                  <strong>{source.file_name}</strong>
                                  <small>
                                    第 {source.page} 页 · 相关度{" "}
                                    {Math.round(source.score * 100)}%
                                  </small>
                                </span>
                                <b aria-hidden="true">＋</b>
                              </summary>
                              <blockquote>{source.excerpt}</blockquote>
                            </details>
                          ))}
                        </div>
                      )}
                    </div>
                  </article>
                ))}
                {loading && (
                  <article className="message assistant thinking">
                    <div className="avatar" aria-hidden="true">
                      知
                    </div>
                    <div className="message-body">
                      <span className="message-author">正在检索课程资料</span>
                      <div className="thinking-line">
                        <i />
                        <i />
                        <i />
                      </div>
                    </div>
                  </article>
                )}
                <div ref={conversationEnd} />
              </div>
            )}
          </div>

          <form className="composer" onSubmit={submit}>
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder={
                apiStatus === "offline"
                  ? "请先启动后端服务…"
                  : "输入课程问题，Enter 发送，Shift + Enter 换行"
              }
              rows={1}
              maxLength={1000}
              disabled={!courseId || apiStatus !== "online"}
              aria-label="输入课程问题"
            />
            <button
              className="send-button"
              type="submit"
              disabled={!question.trim() || loading || apiStatus !== "online"}
              aria-label="发送问题"
            >
              <span aria-hidden="true">↑</span>
            </button>
            <div className="composer-foot">
              <span>LlamaIndex + FAISS</span>
              <span>回答可能有误，请结合引用原文核查</span>
            </div>
          </form>
        </section>
      </div>
    </main>
  );
}
