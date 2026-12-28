"use client";

import { useEffect, useRef, useState } from "react";

type SourceItem = {
  chunk_id: string;
  document_id: string;
  source_file: string;
  page_number: number;
  chunk_index: number;
  similarity: number;
  distance: number;
  snippet: string;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  error?: boolean;
};

type HealthResponse = {
  status: string;
  model: string;
  num_ctx: number;
  chunks_in_chroma: number;
  ollama: {
    reachable: boolean;
    model_available: boolean;
  };
};

type IngestResponse = {
  document_id: string;
  source_file: string;
  pages_extracted: number;
  chunks_created: number;
  total_in_chroma: number;
};

type AskResponse = {
  question: string;
  answer: string;
  model: string;
  sources: SourceItem[];
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";
const REQUEST_TIMEOUT_MS = 130_000;

async function readJson<T>(res: Response): Promise<T | null> {
  const contentType = res.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) return null;
  try {
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

function errorDetail(data: unknown, fallback: string): string {
  if (data && typeof data === "object" && "detail" in data) {
    const detail = (data as { detail?: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) =>
          item && typeof item === "object" && "msg" in item
            ? String((item as { msg?: unknown }).msg)
            : "",
        )
        .filter(Boolean);
      if (messages.length > 0) return messages.join("; ");
    }
  }
  return fallback;
}

async function fetchWithTimeout(
  input: string,
  init: RequestInit,
  timeoutMs: number,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

export default function Page() {
  const [online, setOnline] = useState<boolean | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [docId, setDocId] = useState("");
  const [fileInfo, setFileInfo] = useState("");
  const [fileError, setFileError] = useState(false);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  async function checkStatus(): Promise<void> {
    try {
      const res = await fetchWithTimeout(`${API_BASE}/health`, { cache: "no-store" }, 10_000);
      const data = await readJson<HealthResponse>(res);
      setOnline(res.ok);
      setHealth(res.ok ? data : null);
    } catch {
      setOnline(false);
      setHealth(null);
    }
  }

  useEffect(() => {
    void checkStatus();
    const interval = setInterval(() => void checkStatus(), 15_000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setFileError(false);
    setFileInfo("Mengunggah...");

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/ingest`,
        { method: "POST", body: form },
        REQUEST_TIMEOUT_MS,
      );
      const data = await readJson<IngestResponse>(res);
      if (!res.ok || !data) {
        setFileError(true);
        setFileInfo(`Gagal: ${errorDetail(data, `HTTP ${res.status}`)}`);
        return;
      }
      setDocId(data.document_id);
      setFileInfo(
        `${data.source_file} (${data.pages_extracted} halaman, ${data.chunks_created} chunk)`,
      );
      await checkStatus();
    } catch (err) {
      setFileError(true);
      const aborted = err instanceof DOMException && err.name === "AbortError";
      setFileInfo(
        aborted
          ? "Gagal: upload timeout."
          : "Gagal: tidak dapat terhubung ke server.",
      );
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  }

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || busy) return;

    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setBusy(true);

    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/ask`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            top_k: 3,
            document_id: docId.trim() || null,
          }),
        },
        REQUEST_TIMEOUT_MS,
      );
      const data = await readJson<AskResponse>(res);
      if (!res.ok || !data) {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: `Gagal: ${errorDetail(data, `HTTP ${res.status}`)}`,
            error: true,
          },
        ]);
        return;
      }
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, sources: data.sources ?? [] },
      ]);
    } catch (err) {
      const aborted = err instanceof DOMException && err.name === "AbortError";
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: aborted
            ? "Gagal: permintaan timeout."
            : "Gagal: tidak dapat terhubung ke server.",
          error: true,
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-[#F4F3F1] p-6 text-[#0D0D0D]">
      <div className="mx-auto max-w-5xl space-y-4">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-2 border-[#0D0D0D] bg-white px-4 py-3">
          <h1 className="text-xl font-black tracking-tight">DocMind-AI</h1>
          <div className="flex items-center gap-2 font-mono text-xs font-bold">
            <span className="border border-[#0D0D0D] bg-[#F4F3F1] px-2 py-1">
              LOKAL
            </span>
            <span
              className={`border border-[#0D0D0D] px-2 py-1 ${
                online ? "bg-[#FF1E1E] text-white" : "bg-white text-[#0D0D0D]"
              }`}
            >
              {online === null ? "CEK..." : online ? "ONLINE" : "OFFLINE"}
            </span>
            {online && health?.ollama && (
              <span
                className={`border border-[#0D0D0D] px-2 py-1 ${
                  health.ollama.reachable && health.ollama.model_available
                    ? "bg-white text-[#0D0D0D]"
                    : "bg-[#FF1E1E] text-white"
                }`}
              >
                {!health.ollama.reachable
                  ? "OLLAMA OFF"
                  : health.ollama.model_available
                    ? "OLLAMA OK"
                    : "MODEL BELUM ADA"}
              </span>
            )}
          </div>
        </header>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          {/* Panel File */}
          <aside className="space-y-3 border-2 border-[#0D0D0D] bg-white p-4 md:col-span-4">
            <label className="block font-mono text-xs font-bold uppercase">Upload PDF</label>
            <input
              type="file"
              accept=".pdf"
              disabled={busy}
              onChange={handleUpload}
              className="block w-full border border-[#0D0D0D] bg-[#F4F3F1] p-2 text-xs"
            />
            {fileInfo && (
              <p className={`font-mono text-xs ${fileError ? "text-[#C00000]" : ""}`}>
                {fileInfo}
              </p>
            )}

            <button
              type="button"
              onClick={() => setMessages([])}
              className="w-full border border-[#0D0D0D] py-2 font-mono text-xs font-bold uppercase hover:bg-[#0D0D0D] hover:text-white"
            >
              Reset Chat
            </button>
          </aside>

          {/* Chat & Bukti Sitasi */}
          <main className="flex min-h-[65vh] flex-col border-2 border-[#0D0D0D] bg-white md:col-span-8">
            <div className="flex-1 space-y-3 overflow-y-auto p-4">
              {messages.map((m, i) => (
                <div
                  key={i}
                  className={`border-2 border-[#0D0D0D] p-3 ${
                    m.role === "user" ? "bg-[#F4F3F1]" : "bg-white"
                  }`}
                >
                  <div className="mb-1 font-mono text-[11px] font-bold uppercase">
                    {m.role === "user" ? "Kamu" : m.error ? "Error" : "Jawaban"}
                  </div>
                  <p
                    className={`whitespace-pre-wrap text-sm ${
                      m.error ? "text-[#C00000]" : ""
                    }`}
                  >
                    {m.content}
                  </p>

                  {m.sources && m.sources.length > 0 && (
                    <div className="mt-3 space-y-1.5 border-t border-[#0D0D0D] pt-2">
                      {m.sources.map((s) => (
                        <div
                          key={s.chunk_id}
                          className="border border-[#0D0D0D] bg-[#F4F3F1] p-2 font-mono text-[11px]"
                        >
                          <div className="flex flex-wrap justify-between gap-2 font-bold">
                            <span>
                              {s.source_file} · [p.{s.page_number}] · {s.chunk_id}
                            </span>
                            <span>sim {s.similarity}</span>
                          </div>
                          <p className="mt-1 font-sans text-xs text-neutral-700">{s.snippet}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
              <div ref={chatEndRef} />
            </div>

            <form onSubmit={handleAsk} className="flex border-t-2 border-[#0D0D0D]">
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Tanya isi PDF..."
                maxLength={2000}
                disabled={busy}
                className="flex-1 bg-white px-3 py-2.5 text-sm focus:outline-none"
              />
              <button
                type="submit"
                disabled={busy}
                className="border-l-2 border-[#0D0D0D] bg-[#0D0D0D] px-5 py-2.5 font-mono text-xs font-bold uppercase text-white hover:bg-[#FF1E1E]"
              >
                {busy ? "..." : "Kirim"}
              </button>
            </form>
          </main>
        </div>
      </div>
    </div>
  );
}
