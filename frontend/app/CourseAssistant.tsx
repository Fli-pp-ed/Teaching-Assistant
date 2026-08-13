"use client";

import {
  ChangeEvent,
  FormEvent,
  KeyboardEvent,
  useCallback,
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
  backendId?: number;
  feedback?: "helpful" | "unhelpful" | null;
  generation?: GenerationMetrics | null;
};

type GenerationMetrics = {
  provider: "remote" | "local";
  model: string;
  latency_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  retry_count: number;
};

type Conversation = {
  id: string;
  course_id: string;
  title: string;
  message_count: number;
  updated_at: string;
};

type CourseDraft = {
  id: string;
  name: string;
  teacher: string;
  semester: string;
  description: string;
};

type StoredMessage = {
  id: number;
  role: "user" | "assistant";
  content: string;
  grounded: boolean | null;
  sources: Source[];
  feedback: "helpful" | "unhelpful" | null;
  generation: GenerationMetrics | null;
};

type GenerationStatus = {
  provider: "remote" | "local";
  configured: boolean;
  model: string | null;
  mode: "api";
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

function sourceLocation(source: Source) {
  const unit = source.file_name.toLowerCase().endsWith(".pptx") ? "张" : "页";
  return `第 ${source.page} ${unit}`;
}

export function CourseAssistant() {
  const [courses, setCourses] = useState<Course[]>([]);
  const [courseId, setCourseId] = useState("");
  const [teacherFilter, setTeacherFilter] = useState("");
  const [semesterFilter, setSemesterFilter] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [apiStatus, setApiStatus] = useState<"loading" | "online" | "offline">(
    "loading",
  );
  const [generation, setGeneration] = useState<GenerationStatus | null>(null);
  const [notice, setNotice] = useState("");
  const [showCourseForm, setShowCourseForm] = useState(false);
  const [courseDraft, setCourseDraft] = useState<CourseDraft>({
    id: "",
    name: "",
    teacher: "",
    semester: "",
    description: "",
  });
  const fileInput = useRef<HTMLInputElement>(null);
  const conversationEnd = useRef<HTMLDivElement>(null);

  const selectedCourse = useMemo(
    () => courses.find((course) => course.id === courseId),
    [courseId, courses],
  );
  const teachers = useMemo(
    () => [...new Set(courses.map((course) => course.teacher))],
    [courses],
  );
  const semesters = useMemo(
    () => [...new Set(courses.map((course) => course.semester))],
    [courses],
  );
  const filteredCourses = useMemo(
    () =>
      courses.filter(
        (course) =>
          (!teacherFilter || course.teacher === teacherFilter) &&
          (!semesterFilter || course.semester === semesterFilter),
      ),
    [courses, semesterFilter, teacherFilter],
  );

  const loadCourses = useCallback(async (preferredCourse?: string) => {
    try {
      const [healthResponse, coursesResponse] = await Promise.all([
        fetch(`${API_URL}/api/health`),
        fetch(`${API_URL}/api/courses`),
      ]);
      if (!healthResponse.ok || !coursesResponse.ok) {
        throw new Error("课程服务加载失败");
      }
      const health = await healthResponse.json();
      const data: Course[] = await coursesResponse.json();
      setGeneration(health.generation);
      setCourses(data);
      setCourseId((current) => preferredCourse || current || data[0]?.id || "");
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
      setGeneration(null);
    }
  }, []);

  const loadConversations = useCallback(async (currentCourse: string) => {
    try {
      const response = await fetch(
        `${API_URL}/api/conversations?course_id=${encodeURIComponent(currentCourse)}`,
      );
      if (!response.ok) throw new Error("会话历史加载失败");
      setConversations(await response.json());
    } catch {
      setConversations([]);
    }
  }, []);

  useEffect(() => {
    loadCourses();
  }, [loadCourses]);

  useEffect(() => {
    conversationEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (courseId) loadConversations(courseId);
  }, [courseId, loadConversations]);

  async function openConversation(identifier: string) {
    try {
      const response = await fetch(`${API_URL}/api/conversations/${identifier}`);
      if (!response.ok) throw new Error("会话读取失败");
      const data = await response.json();
      setConversationId(identifier);
      setMessages(
        data.messages.map((message: StoredMessage) => ({
          id: `history-${message.id}`,
          backendId: message.id,
          role: message.role,
          content: message.content,
          grounded: message.grounded,
          sources: message.sources,
          feedback: message.feedback,
          generation: message.generation,
        })),
      );
      setNotice("");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "会话读取失败");
    }
  }

  function startNewConversation() {
    setConversationId(null);
    setMessages([]);
    setNotice("");
  }

  async function ask(rawQuestion?: string) {
    const content = (rawQuestion ?? question).trim();
    if (!content || !courseId || loading) return;

    const userMessage: Message = {
      id: createId(),
      role: "user",
      content,
    };
    const streamingMessageId = `stream-${createId()}`;
    setMessages((current) => [
      ...current,
      userMessage,
      {
        id: streamingMessageId,
        role: "assistant",
        content: "",
        grounded: false,
        sources: [],
      },
    ]);
    setQuestion("");
    setLoading(true);
    setNotice("");
    let backendReached = false;

    try {
      const response = await fetch(`${API_URL}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          course_id: courseId,
          question: content,
          top_k: 3,
          conversation_id: conversationId,
        }),
      });
      backendReached = true;
      setApiStatus("online");
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.detail ?? "问答请求失败");
      }
      if (!response.body) throw new Error("浏览器无法读取流式回答");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finished = false;
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() ?? "";
        for (const block of blocks) {
          const event = block.match(/^event: (.+)$/m)?.[1];
          const rawData = block.match(/^data: (.+)$/m)?.[1];
          if (!event || !rawData) continue;
          const data = JSON.parse(rawData);
          if (event === "sources") {
            setMessages((current) =>
              current.map((message) =>
                message.id === streamingMessageId
                  ? { ...message, grounded: data.grounded, sources: data.sources }
                  : message,
              ),
            );
          } else if (event === "delta") {
            setMessages((current) =>
              current.map((message) =>
                message.id === streamingMessageId
                  ? { ...message, content: message.content + data.text }
                  : message,
              ),
            );
          } else if (event === "done") {
            finished = true;
            setConversationId(data.conversation_id);
            setMessages((current) =>
              current.map((message) =>
                message.id === streamingMessageId
                  ? {
                      ...message,
                      id: `answer-${data.message_id}`,
                      backendId: data.message_id,
                      grounded: data.grounded,
                      generation: data.generation,
                    }
                  : message,
              ),
            );
          } else if (event === "error") {
            throw new Error(data.detail ?? "流式问答失败");
          }
        }
        if (done) break;
      }
      if (!finished) throw new Error("回答流意外结束");
      await loadConversations(courseId);
    } catch (error) {
      setMessages((current) =>
        current.map((message) =>
          message.id === streamingMessageId
            ? {
                ...message,
                content:
                  error instanceof Error
                    ? `回答生成失败：${error.message}`
                    : "回答生成失败。",
                grounded: false,
                sources: [],
              }
            : message,
        ),
      );
      setApiStatus(backendReached ? "online" : "offline");
    } finally {
      setLoading(false);
    }
  }

  async function submitFeedback(
    messageId: number,
    rating: "helpful" | "unhelpful",
  ) {
    try {
      const response = await fetch(`${API_URL}/api/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: messageId, rating }),
      });
      if (!response.ok) throw new Error("反馈保存失败");
      setMessages((current) =>
        current.map((message) =>
          message.backendId === messageId ? { ...message, feedback: rating } : message,
        ),
      );
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "反馈保存失败");
    }
  }

  async function createCourse(event: FormEvent) {
    event.preventDefault();
    setNotice("");
    try {
      const response = await fetch(`${API_URL}/api/courses`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(courseDraft),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "课程创建失败");
      setShowCourseForm(false);
      setCourseDraft({ id: "", name: "", teacher: "", semester: "", description: "" });
      await loadCourses(data.id);
      setConversationId(null);
      setMessages([]);
      setNotice("课程已创建，现在可以上传课程资料。");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "课程创建失败");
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
            ? generation?.configured
              ? `${generation.provider === "remote" ? "远程" : "本地"}模型 API 已配置`
              : "待配置模型 API"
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
          <div className="course-filters" aria-label="课程筛选">
            <select
              value={teacherFilter}
              onChange={(event) => setTeacherFilter(event.target.value)}
              aria-label="按教师筛选"
            >
              <option value="">全部教师</option>
              {teachers.map((teacher) => <option key={teacher}>{teacher}</option>)}
            </select>
            <select
              value={semesterFilter}
              onChange={(event) => setSemesterFilter(event.target.value)}
              aria-label="按学期筛选"
            >
              <option value="">全部学期</option>
              {semesters.map((semester) => <option key={semester}>{semester}</option>)}
            </select>
          </div>
          <div className="select-wrap">
            <select
              id="course-select"
              value={courseId}
              onChange={(event) => {
                setCourseId(event.target.value);
                startNewConversation();
              }}
              disabled={!courses.length}
            >
              {!courses.length && <option>等待课程数据</option>}
              {filteredCourses.map((course) => (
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
              accept=".pdf,.pptx,.ppt,.txt,.md"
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
          <button
            className="course-create-toggle"
            type="button"
            onClick={() => setShowCourseForm((current) => !current)}
          >
            {showCourseForm ? "收起课程表单" : "＋ 新建课程知识库"}
          </button>
          {showCourseForm && (
            <form className="course-create-form" onSubmit={createCourse}>
              <input required minLength={2} placeholder="课程 ID，如 data_structures" value={courseDraft.id} onChange={(event) => setCourseDraft({ ...courseDraft, id: event.target.value.toLowerCase() })} />
              <input required placeholder="课程名称" value={courseDraft.name} onChange={(event) => setCourseDraft({ ...courseDraft, name: event.target.value })} />
              <div>
                <input placeholder="教师" value={courseDraft.teacher} onChange={(event) => setCourseDraft({ ...courseDraft, teacher: event.target.value })} />
                <input placeholder="学期" value={courseDraft.semester} onChange={(event) => setCourseDraft({ ...courseDraft, semester: event.target.value })} />
              </div>
              <textarea placeholder="课程说明" rows={2} value={courseDraft.description} onChange={(event) => setCourseDraft({ ...courseDraft, description: event.target.value })} />
              <button type="submit">创建课程</button>
            </form>
          )}
          {notice && <p className="notice">{notice}</p>}

          <section className="history-panel" aria-label="会话历史">
            <div className="history-heading">
              <strong>最近会话</strong>
              <button type="button" onClick={startNewConversation}>新对话</button>
            </div>
            {!conversations.length ? (
              <p>还没有保存的问答记录</p>
            ) : (
              conversations.slice(0, 5).map((conversation) => (
                <button
                  className={conversation.id === conversationId ? "active" : ""}
                  type="button"
                  key={conversation.id}
                  onClick={() => openConversation(conversation.id)}
                >
                  <span>{conversation.title}</span>
                  <small>{conversation.message_count} 条消息</small>
                </button>
              ))
            )}
          </section>

          <div className="pipeline-note">
            <span className="pipeline-icon" aria-hidden="true">
              3
            </span>
            <div>
              <strong>可验证的 RAG 流程</strong>
              <p>
                文档切分 · FAISS 检索 · {generation?.provider === "local" ? "本地" : "远程"} API 生成
              </p>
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
                onClick={startNewConversation}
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
                      disabled={
                        !courseId ||
                        apiStatus !== "online" ||
                        !generation?.configured
                      }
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
                                    {sourceLocation(source)} · 相关度{" "}
                                    {Math.round(source.score * 100)}%
                                  </small>
                                </span>
                                <b aria-hidden="true">＋</b>
                              </summary>
                              <blockquote>{source.excerpt}</blockquote>
                            </details>
                          ))}
                          {message.generation && (
                            <div className="generation-meta">
                              <span>{message.generation.model}</span>
                              <span>{message.generation.latency_ms} ms</span>
                              {message.generation.total_tokens !== null && (
                                <span>{message.generation.total_tokens} tokens</span>
                              )}
                              {message.generation.retry_count > 0 && (
                                <span>重试 {message.generation.retry_count} 次</span>
                              )}
                            </div>
                          )}
                          {message.backendId && (
                            <div className="feedback-row" aria-label="回答反馈">
                              <span>这个回答有帮助吗？</span>
                              <button
                                className={message.feedback === "helpful" ? "selected" : ""}
                                type="button"
                                onClick={() => submitFeedback(message.backendId!, "helpful")}
                              >
                                有帮助
                              </button>
                              <button
                                className={message.feedback === "unhelpful" ? "selected" : ""}
                                type="button"
                                onClick={() => submitFeedback(message.backendId!, "unhelpful")}
                              >
                                没帮助
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </article>
                ))}
                {loading && !messages.some((message) => message.id.startsWith("stream-")) && (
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
                  : !generation?.configured
                    ? "请先在后端配置大模型 API…"
                  : "输入课程问题，Enter 发送，Shift + Enter 换行"
              }
              rows={1}
              maxLength={1000}
              disabled={!courseId || apiStatus !== "online" || !generation?.configured}
              aria-label="输入课程问题"
            />
            <button
              className="send-button"
              type="submit"
              disabled={
                !question.trim() ||
                loading ||
                apiStatus !== "online" ||
                !generation?.configured
              }
              aria-label="发送问题"
            >
              <span aria-hidden="true">↑</span>
            </button>
            <div className="composer-foot">
              <span>
                LlamaIndex + FAISS + {generation?.provider === "local" ? "Local" : "Remote"} API
              </span>
              <span>回答可能有误，请结合引用原文核查</span>
            </div>
          </form>
        </section>
      </div>
    </main>
  );
}
