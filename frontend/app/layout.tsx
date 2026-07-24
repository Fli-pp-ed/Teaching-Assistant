import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000",
  ),
  title: "课程智答｜可追溯的课程 RAG 助手",
  description:
    "基于 LlamaIndex 与 FAISS 的课程资料检索问答系统，回答附带文件、页码和原文依据。",
  icons: {
    icon: "/favicon.svg",
    shortcut: "/favicon.svg",
  },
  openGraph: {
    title: "课程智答",
    description: "每条回答，都有资料依据。",
    images: [{ url: "/og.png", width: 1536, height: 1024 }],
    locale: "zh_CN",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "课程智答",
    description: "每条回答，都有资料依据。",
    images: ["/og.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
