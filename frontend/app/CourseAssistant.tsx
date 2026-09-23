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
  formula_count?: number;
  chart_count?: number;
  visual_elements?: string[];
};

type FormulaStructure = {
  original: string;
  latex: string;
  mathml: string;
  variables: string[];
  confidence: number;
};

type ChartSemantic = {
  type: string;
  title: string;
  categories: string[];
  series: { name: string; values: number[]; trend: string; min: number | null; max: number | null }[];
  summary: string;
};

type VisualPage = {
  file_name: string;
  page: number;
  formula_count: number;
  chart_count: number;
  visual_elements: string[];
  formulas: FormulaStructure[];
  charts: ChartSemantic[];
  excerpt: string;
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

type OCRStatus = {
  enabled: boolean;
  configured: boolean;
  provider: "remote" | "local";
  model: string | null;
};

type CourseDocument = {
  file_name: string;
  type: string;
  size: number;
  modified_at: string;
  pages: number;
  chunks: number;
  ocr_pages: number;
  pending_ocr_pages: number;
  status: "pending" | "outdated" | "indexed";
  indexed: boolean;
  indexed_at: string | null;
  review_status: "pending" | "approved" | "rejected";
  formula_count: number;
  chart_count: number;
  visual_elements: string[];
};

type AdminStatus = {
  configured: boolean;
  username: string;
};

type BackgroundTask = {
  id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  result: Course | null;
  error: string | null;
};

type ReviewPlan = {
  id: string;
  goal: string;
  days: number;
  daily_minutes: number;
  items: { day: number; review_date: string; topic: string; activity: string; minutes: number; status: string }[];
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

function previewToken() {
  return typeof window === "undefined"
    ? ""
    : window.sessionStorage.getItem("course-rag-admin-token") ?? "";
}

function sourceDocumentUrl(courseId: string, source: Source) {
  const base = `${API_URL}/api/courses/${encodeURIComponent(courseId)}/documents/${encodeURIComponent(source.file_name)}`;
  const token = previewToken();
  const query = token ? `?access_token=${encodeURIComponent(token)}` : "";
  return source.file_name.toLowerCase().endsWith(".pdf")
    ? `${base}${query}#page=${source.page}`
    : `${base}${query}`;
}

function documentUrl(courseId: string, fileName: string) {
  const token = previewToken();
  const query = token ? `?access_token=${encodeURIComponent(token)}` : "";
  return `${API_URL}/api/courses/${encodeURIComponent(courseId)}/documents/${encodeURIComponent(fileName)}${query}`;
}

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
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
  const [ocr, setOcr] = useState<OCRStatus | null>(null);
  const [documents, setDocuments] = useState<CourseDocument[]>([]);
  const [visualDetails, setVisualDetails] = useState<Record<string, VisualPage[]>>({});
  const [expandedVisual, setExpandedVisual] = useState<string | null>(null);
  const [documentAction, setDocumentAction] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const [adminStatus, setAdminStatus] = useState<AdminStatus | null>(null);
  const [adminToken, setAdminToken] = useState("");
  const [sessionRole, setSessionRole] = useState("");
  const [adminUsername, setAdminUsername] = useState("admin");
  const [adminPassword, setAdminPassword] = useState("");
  const [activeTask, setActiveTask] = useState<BackgroundTask | null>(null);
  const [showCourseForm, setShowCourseForm] = useState(false);
  const [agentMode, setAgentMode] = useState(false);
  const [reviewPlan, setReviewPlan] = useState<ReviewPlan | null>(null);
  const [planTopicInput, setPlanTopicInput] = useState("");
  const [planLoading, setPlanLoading] = useState(false);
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
  const canWrite = !adminStatus?.configured || ["admin", "teacher"].includes(sessionRole);
  const canReview = !adminStatus?.configured || ["admin", "teacher", "reviewer"].includes(sessionRole);
  const canCreateCourse = !adminStatus?.configured || sessionRole === "admin";
  const adminHeaders = useCallback(
    (json = false) => {
      const headers: Record<string, string> = {};
      if (json) headers["Content-Type"] = "application/json";
      if (adminToken) headers.Authorization = `Bearer ${adminToken}`;
      return headers;
    },
    [adminToken],
  );

  const loadCourses = useCallback(async (preferredCourse?: string) => {
    try {
      const [healthResponse, coursesResponse, adminResponse] = await Promise.all([
        fetch(`${API_URL}/api/health`),
        fetch(`${API_URL}/api/courses`),
        fetch(`${API_URL}/api/admin/status`),
      ]);
      if (!healthResponse.ok || !coursesResponse.ok || !adminResponse.ok) {
        throw new Error("课程服务加载失败");
      }
      const health = await healthResponse.json();
      const data: Course[] = await coursesResponse.json();
      const admin: AdminStatus = await adminResponse.json();
      setGeneration(health.generation);
      setOcr(health.ocr ?? null);
      setCourses(data);
      setAdminStatus(admin);
      setAdminUsername(admin.username);
      setCourseId((current) => preferredCourse || current || data[0]?.id || "");
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
      setGeneration(null);
      setOcr(null);
    }
  }, []);

  const loadConversations = useCallback(async (currentCourse: string) => {
    try {
      const response = await fetch(
        `${API_URL}/api/conversations?course_id=${encodeURIComponent(currentCourse)}`,
        { headers: adminHeaders() },
      );
      if (!response.ok) throw new Error("会话历史加载失败");
      setConversations(await response.json());
    } catch {
      setConversations([]);
    }
  }, [adminHeaders]);

  const loadDocuments = useCallback(async (currentCourse: string) => {
    try {
      const response = await fetch(
        `${API_URL}/api/courses/${encodeURIComponent(currentCourse)}/documents`,
        { headers: adminHeaders() },
      );
      if (!response.ok) throw new Error("资料列表加载失败");
      setDocuments(await response.json());
    } catch {
      setDocuments([]);
    }
  }, [adminHeaders]);

  const loadReviewPlan = useCallback(async (currentCourse: string) => {
    try {
      const response = await fetch(
        `${API_URL}/api/courses/${encodeURIComponent(currentCourse)}/review-plan`,
        { headers: adminHeaders() },
      );
      if (!response.ok) throw new Error("复习计划加载失败");
      setReviewPlan(await response.json());
    } catch {
      setReviewPlan(null);
    }
  }, [adminHeaders]);

  useEffect(() => {
    setAdminToken(window.sessionStorage.getItem("course-rag-admin-token") ?? "");
    setSessionRole(window.sessionStorage.getItem("course-rag-admin-role") ?? "");
    loadCourses();
  }, [loadCourses]);

  useEffect(() => {
    conversationEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (courseId) {
      loadConversations(courseId);
      loadDocuments(courseId);
      loadReviewPlan(courseId);
    } else {
      setDocuments([]);
      setReviewPlan(null);
    }
  }, [courseId, loadConversations, loadDocuments, loadReviewPlan]);

  async function openConversation(identifier: string) {
    try {
      const response = await fetch(`${API_URL}/api/conversations/${identifier}`, {
        headers: adminHeaders(),
      });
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

  async function inspectVisuals(fileName: string) {
    if (!courseId) return;
    if (expandedVisual === fileName) {
      setExpandedVisual(null);
      return;
    }
    setExpandedVisual(fileName);
    if (visualDetails[fileName]) return;
    try {
      const response = await fetch(
        `${API_URL}/api/courses/${encodeURIComponent(courseId)}/documents/${encodeURIComponent(fileName)}/visuals`,
        { headers: adminHeaders() },
      );
      if (!response.ok) throw new Error("视觉解析结果读取失败");
      const data: VisualPage[] = await response.json();
      setVisualDetails((current) => ({ ...current, [fileName]: data }));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "视觉解析结果读取失败");
    }
  }

  async function createReviewPlan() {
    if (!courseId || planLoading) return;
    setPlanLoading(true);
    try {
      const topics = planTopicInput
        .split(/[，,\n]/)
        .map((topic) => topic.trim())
        .filter(Boolean);
      const response = await fetch(
        `${API_URL}/api/courses/${encodeURIComponent(courseId)}/review-plan`,
        {
          method: "POST",
          headers: adminHeaders(true),
          body: JSON.stringify({
            goal: "完成本阶段课程复习",
            topics,
            days: 7,
            daily_minutes: 30,
          }),
        },
      );
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "复习计划生成失败");
      setReviewPlan(data);
      setNotice("已根据课程与学习进度生成复习计划。");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "复习计划生成失败");
    } finally {
      setPlanLoading(false);
    }
  }

  async function askAgent(content: string) {
    const userMessage: Message = { id: createId(), role: "user", content };
    const agentMessageId = `agent-${createId()}`;
    setMessages((current) => [
      ...current,
      userMessage,
      { id: agentMessageId, role: "assistant", content: "", grounded: false, sources: [] },
    ]);
    setQuestion("");
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/api/agent/run`, {
        method: "POST",
        headers: adminHeaders(true),
        body: JSON.stringify({ course_id: courseId, message: content }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "Agent 执行失败");
      const toolNote = data.tools_used?.length
        ? `\n\n已自主调用：${data.tools_used.map((tool: { name: string }) => tool.name).join("、")}`
        : "";
      setMessages((current) =>
        current.map((message) =>
          message.id === agentMessageId
            ? { ...message, content: `${data.answer}${toolNote}`, grounded: data.tools_used?.some((tool: { name: string }) => tool.name === "search_course_materials") }
            : message,
        ),
      );
    } catch (error) {
      setMessages((current) =>
        current.map((message) =>
          message.id === agentMessageId
            ? { ...message, content: error instanceof Error ? `Agent 执行失败：${error.message}` : "Agent 执行失败。" }
            : message,
        ),
      );
    } finally {
      setLoading(false);
    }
  }

  async function ask(rawQuestion?: string) {
    const content = (rawQuestion ?? question).trim();
    if (!content || !courseId || loading) return;
    if (agentMode) {
      await askAgent(content);
      return;
    }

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
        headers: adminHeaders(true),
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
        headers: adminHeaders(true),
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

  async function loginAdmin(event: FormEvent) {
    event.preventDefault();
    setNotice("");
    try {
      const response = await fetch(`${API_URL}/api/admin/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: adminUsername, password: adminPassword }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "管理员登录失败");
      window.sessionStorage.setItem("course-rag-admin-token", data.access_token);
      setAdminToken(data.access_token);
      setSessionRole(data.role ?? "student");
      window.sessionStorage.setItem("course-rag-admin-role", data.role ?? "student");
      setAdminPassword("");
      setNotice("管理员已登录，可以维护课程资料。");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "管理员登录失败");
    }
  }

  async function waitForTask(task: BackgroundTask) {
    setActiveTask(task);
    let current = task;
    for (let attempt = 0; attempt < 600; attempt += 1) {
      if (current.status === "completed") return current;
      if (current.status === "failed") {
        throw new Error(current.error ?? "后台任务失败");
      }
      await new Promise((resolve) => window.setTimeout(resolve, 500));
      const response = await fetch(`${API_URL}/api/tasks/${current.id}`, {
        headers: adminHeaders(),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "任务状态读取失败");
      current = data;
      setActiveTask(current);
    }
    throw new Error("后台任务处理超时，请稍后刷新查看");
  }

  async function createCourse(event: FormEvent) {
    event.preventDefault();
    setNotice("");
    try {
      const response = await fetch(`${API_URL}/api/courses`, {
        method: "POST",
        headers: adminHeaders(true),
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
        `${API_URL}/api/courses/${courseId}/documents/async`,
        { method: "POST", headers: adminHeaders(), body: form },
      );
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "上传失败");
      await waitForTask(data);
      await Promise.all([loadCourses(courseId), loadDocuments(courseId)]);
      setNotice(`“${file.name}”已上传、解析并更新 FAISS 索引，等待审核。`);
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
        `${API_URL}/api/courses/${courseId}/reindex/async`,
        { method: "POST", headers: adminHeaders() },
      );
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "索引重建失败");
      await waitForTask(data);
      await Promise.all([loadCourses(courseId), loadDocuments(courseId)]);
      setNotice("LlamaIndex + FAISS 索引已重新建立。");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "索引重建失败。");
    } finally {
      setUploading(false);
    }
  }

  async function reindexDocument(fileName: string) {
    if (!courseId || documentAction) return;
    setDocumentAction(fileName);
    setNotice("");
    try {
      const response = await fetch(
        `${documentUrl(courseId, fileName)}/reindex/async`,
        { method: "POST", headers: adminHeaders() },
      );
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "资料重新解析失败");
      await waitForTask(data);
      await Promise.all([loadCourses(courseId), loadDocuments(courseId)]);
      setNotice(`“${fileName}”已重新解析并更新索引。`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "资料重新解析失败。");
    } finally {
      setDocumentAction(null);
    }
  }

  async function deleteDocument(fileName: string) {
    if (!courseId || documentAction) return;
    if (!window.confirm(`确定删除“${fileName}”吗？删除后将自动重建课程索引。`)) {
      return;
    }
    setDocumentAction(fileName);
    setNotice("");
    try {
      const response = await fetch(documentUrl(courseId, fileName), {
        method: "DELETE",
        headers: adminHeaders(),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "资料删除失败");
      await Promise.all([loadCourses(courseId), loadDocuments(courseId)]);
      setNotice(`“${fileName}”已删除，课程索引已更新。`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "资料删除失败。");
    } finally {
      setDocumentAction(null);
    }
  }

  async function reviewDocument(
    fileName: string,
    status: "approved" | "rejected",
  ) {
    if (!courseId || documentAction) return;
    setDocumentAction(fileName);
    setNotice("");
    try {
      const response = await fetch(`${documentUrl(courseId, fileName)}/review`, {
        method: "PATCH",
        headers: adminHeaders(true),
        body: JSON.stringify({ status }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail ?? "资料审核失败");
      await loadDocuments(courseId);
      setNotice(`“${fileName}”已${status === "approved" ? "通过" : "驳回"}审核。`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "资料审核失败");
    } finally {
      setDocumentAction(null);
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

          {adminStatus?.configured && !adminToken ? (
            <form className="admin-login" onSubmit={loginAdmin}>
              <strong>用户登录</strong>
              <input
                aria-label="管理员用户名"
                value={adminUsername}
                onChange={(event) => setAdminUsername(event.target.value)}
                autoComplete="username"
              />
              <input
                aria-label="管理员密码"
                type="password"
                value={adminPassword}
                onChange={(event) => setAdminPassword(event.target.value)}
                autoComplete="current-password"
                placeholder="密码"
                required
              />
              <button type="submit">登录</button>
            </form>
          ) : adminStatus?.configured ? (
            <div className="admin-session">
              <span>已登录：{sessionRole}</span>
              <button
                type="button"
                onClick={() => {
                  window.sessionStorage.removeItem("course-rag-admin-token");
                  window.sessionStorage.removeItem("course-rag-admin-role");
                  setAdminToken("");
                  setSessionRole("");
                }}
              >
                退出
              </button>
            </div>
          ) : null}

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
              disabled={!courseId || uploading || apiStatus !== "online" || !canWrite}
            >
              <span aria-hidden="true">＋</span>
              {uploading ? "正在处理资料" : "添加课程资料"}
            </button>
            <button
              className="secondary-action"
              type="button"
              onClick={rebuildIndex}
              disabled={!courseId || uploading || apiStatus !== "online" || !canWrite}
            >
              重新建立索引
            </button>
          </div>
          <button
            className="course-create-toggle"
            type="button"
            onClick={() => setShowCourseForm((current) => !current)}
            disabled={!canCreateCourse}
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
          {activeTask && (
            <div className="task-progress" aria-live="polite">
              <div>
                <strong>{activeTask.message}</strong>
                <span>{activeTask.progress}%</span>
              </div>
              <progress max="100" value={activeTask.progress} />
            </div>
          )}

          <section className="document-panel" aria-label="课程资料管理">
            <div className="document-heading">
              <strong>资料管理</strong>
              <span>{documents.length} 份</span>
            </div>
            {!documents.length ? (
              <p className="document-empty">当前课程还没有资料</p>
            ) : (
              <div className="document-list">
                {documents.map((document) => (
                  <article className="document-item" key={document.file_name}>
                    <div className="document-title">
                      <a
                        href={documentUrl(courseId, document.file_name)}
                        target="_blank"
                        rel="noreferrer"
                        title={document.file_name}
                      >
                        {document.file_name}
                      </a>
                      <span className={`document-status ${document.status}`}>
                        {document.status === "indexed"
                          ? "已索引"
                          : document.status === "outdated"
                            ? "需要更新"
                            : "等待索引"}
                      </span>
                    </div>
                    <p>
                      {formatFileSize(document.size)} · {document.pages} 页/张 · {document.chunks} 片段
                    </p>
                    {(document.formula_count > 0 || document.chart_count > 0) && (
                      <p className="document-visuals">
                        {document.formula_count > 0 ? `公式 ${document.formula_count} 个` : ""}
                        {document.formula_count > 0 && document.chart_count > 0 ? " · " : ""}
                        {document.chart_count > 0 ? `图表 ${document.chart_count} 个` : ""}
                      </p>
                    )}
                    <p className={`review-status ${document.review_status}`}>
                      审核：{document.review_status === "approved"
                        ? "已通过"
                        : document.review_status === "rejected"
                          ? "已驳回"
                          : "待审核"}
                    </p>
                    {(document.ocr_pages > 0 || document.pending_ocr_pages > 0) && (
                      <p className="document-ocr">
                        OCR {document.ocr_pages} 页
                        {document.pending_ocr_pages > 0
                          ? ` · ${document.pending_ocr_pages} 页待识别`
                          : ""}
                      </p>
                    )}
                    <div className="document-actions">
                      {(document.formula_count > 0 || document.chart_count > 0) && (
                        <button
                          type="button"
                          onClick={() => inspectVisuals(document.file_name)}
                        >
                          {expandedVisual === document.file_name ? "收起解析" : "查看公式/图表"}
                        </button>
                      )}
                      {document.review_status !== "approved" && (
                        <button
                          type="button"
                          onClick={() => reviewDocument(document.file_name, "approved")}
                          disabled={documentAction !== null || !canReview}
                        >
                          通过
                        </button>
                      )}
                      {document.review_status !== "rejected" && (
                        <button
                          type="button"
                          onClick={() => reviewDocument(document.file_name, "rejected")}
                          disabled={documentAction !== null || !canReview}
                        >
                          驳回
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => reindexDocument(document.file_name)}
                        disabled={documentAction !== null || !canWrite}
                      >
                        {documentAction === document.file_name ? "处理中" : "重新解析"}
                      </button>
                      <button
                        className="danger"
                        type="button"
                        onClick={() => deleteDocument(document.file_name)}
                        disabled={documentAction !== null || !canWrite}
                      >
                        删除
                      </button>
                    </div>
                    {expandedVisual === document.file_name && (
                      <div className="visual-detail-list">
                        {(visualDetails[document.file_name] ?? []).map((page) => (
                          <div key={`${page.file_name}-${page.page}`} className="visual-detail-page">
                            <strong>第 {page.page} 页/张</strong>
                            {page.formulas.map((formula, index) => (
                              <p key={`formula-${index}`}><span>公式</span> <code>{formula.latex}</code></p>
                            ))}
                            {page.charts.map((chart, index) => (
                              <p key={`chart-${index}`}><span>图表</span> {chart.summary}</p>
                            ))}
                          </div>
                        ))}
                        {!visualDetails[document.file_name] && <p>正在读取结构化解析…</p>}
                      </div>
                    )}
                  </article>
                ))}
              </div>
            )}
          </section>

          <section className="review-plan-panel" aria-label="自主复习计划">
            <div className="document-heading">
              <strong>自主复习计划</strong>
              <span>{reviewPlan ? `${reviewPlan.days} 天` : "Agent"}</span>
            </div>
            <p className="review-plan-hint">输入需要重点复习的主题，Agent 会按掌握度安排间隔复习。</p>
            <textarea
              value={planTopicInput}
              onChange={(event) => setPlanTopicInput(event.target.value)}
              placeholder="例如：卷积，采样定理，傅里叶变换"
              rows={2}
            />
            <button type="button" onClick={createReviewPlan} disabled={planLoading || !courseId}>
              {planLoading ? "正在生成…" : "生成 7 天计划"}
            </button>
            {reviewPlan && (
              <div className="review-plan-items">
                {reviewPlan.items.slice(0, 7).map((item) => (
                  <div key={`${item.day}-${item.topic}`}>
                    <span>第 {item.day} 天 · {item.review_date}</span>
                    <strong>{item.topic}</strong>
                    <small>{item.activity} · {item.minutes} 分钟</small>
                  </div>
                ))}
              </div>
            )}
          </section>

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
              <p>
                图片 OCR · {ocr?.configured ? `${ocr.provider === "local" ? "本地" : "远程"} ${ocr.model}` : ocr?.enabled ? "配置不完整" : "按需启用"}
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
            <div className="assistant-mode" aria-label="回答模式">
              <button type="button" className={!agentMode ? "active" : ""} onClick={() => setAgentMode(false)}>
                RAG 问答
              </button>
              <button type="button" className={agentMode ? "active" : ""} onClick={() => setAgentMode(true)}>
                LangChain Agent
              </button>
            </div>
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
                  {agentMode
                    ? "Agent 会自主选择检索、公式/图表解析和复习计划工具，再给出带边界的建议。"
                    : "我会先检索课程知识库，再根据找到的原文回答。资料不足时，我会明确告诉你。"}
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
                                    {source.visual_elements?.length
                                      ? ` · ${source.visual_elements.includes("formula") ? "公式" : ""}${source.visual_elements.includes("formula") && source.visual_elements.includes("chart") ? "、" : ""}${source.visual_elements.includes("chart") ? "图表" : ""}`
                                      : ""}
                                  </small>
                                </span>
                                <b aria-hidden="true">＋</b>
                              </summary>
                              <blockquote>{source.excerpt}</blockquote>
                              <a
                                className="source-open"
                                href={sourceDocumentUrl(courseId, source)}
                                target="_blank"
                                rel="noreferrer"
                              >
                                打开原文
                              </a>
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
                  : agentMode
                    ? "让 Agent 检索资料、解析图表或安排复习…"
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
