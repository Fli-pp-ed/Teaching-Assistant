import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import test from "node:test";

const projectRoot = new URL("../", import.meta.url);

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  );
}

test("server-renders the course RAG workspace", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>课程智答｜可追溯的课程 RAG 助手<\/title>/);
  assert.match(html, /把课程资料变成可追溯的答案/);
  assert.match(html, /今天想弄懂什么/);
  assert.match(html, /LlamaIndex \+ FAISS/);
  assert.match(html, /Remote.*API/);
  assert.match(html, /添加课程资料/);
  assert.match(html, /accept="\.pdf,\.pptx,\.ppt,\.txt,\.md"/);
  assert.doesNotMatch(html, /codex-preview|Your site is taking shape/);
});

test("removes starter assets and configures the production shell", async () => {
  const [page, assistant, layout, packageJson] = await Promise.all([
    readFile(new URL("../app/page.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/CourseAssistant.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/layout.tsx", import.meta.url), "utf8"),
    readFile(new URL("../package.json", import.meta.url), "utf8"),
  ]);

  assert.match(page, /CourseAssistant/);
  assert.match(assistant, /打开原文/);
  assert.match(assistant, /sourceDocumentUrl/);
  assert.match(assistant, /资料管理/);
  assert.match(assistant, /重新解析/);
  assert.match(assistant, /method: "DELETE"/);
  assert.match(assistant, /管理员登录/);
  assert.match(assistant, /documents\/async/);
  assert.match(assistant, /task-progress/);
  assert.match(assistant, /reviewDocument/);
  assert.match(assistant, /用户登录/);
  assert.match(assistant, /公式/);
  assert.match(assistant, /图表/);
  assert.match(assistant, /LangChain Agent/);
  assert.match(assistant, /自主复习计划/);
  assert.match(assistant, /查看公式\/图表/);
  assert.match(layout, /课程智答/);
  assert.match(layout, /openGraph/);
  assert.doesNotMatch(packageJson, /react-loading-skeleton/);
  await assert.rejects(access(new URL("app\/_sites-preview", projectRoot)));
  await access(new URL("public\/og.png", projectRoot));
});
