"use client";

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";

import { DocumentScannerArt } from "./DocumentScannerArt";
import {
  AlertIcon,
  ArrowUpIcon,
  BookOpenIcon,
  CheckIcon,
  CpuIcon,
  FileTextIcon,
  QuoteIcon,
  RotateIcon,
  SquareIcon,
  TrashIcon,
  UploadIcon,
} from "./icons";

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

type DocInfo = {
  id: string;
  name: string;
  pages: number;
  chunks: number;
};

type AskState = "idle" | "loading" | "done" | "error";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  error?: boolean;
  state?: AskState;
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

type DeleteResponse = {
  document_id: string;
  deleted_chunks: number;
  deleted_files: number;
};

type AskResponse = {
  question: string;
  answer: string;
  model: string;
  sources: SourceItem[];
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";
const REQUEST_TIMEOUT_MS = 130_000;
const MAX_QUESTION = 2000;

function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function formatCount(n: number): string {
  return n.toLocaleString("id-ID");
}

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

function AnswerBody({
  content,
  onCite,
}: {
  content: string;
  onCite: (page: number) => void;
}) {
  const parts = content.split(/(\[(?:\s*p\.\s*\d+\s*[,;]*)+\s*\])/gi);
  return (
    <>
      {parts.map((part, i) => {
        const pages = Array.from(part.matchAll(/p\.\s*(\d+)/gi)).map((m) =>
          Number(m[1]),
        );
        if (pages.length === 0) return <Fragment key={i}>{part}</Fragment>;
        return (
          <Fragment key={i}>
            {pages.map((page, pi) => (
              <Fragment key={`${page}-${pi}`}>
                {pi > 0 && ", "}
                <button
                  type="button"
                  className="citation-tag transition-colors hover:border-accent hover:bg-accent hover:text-white"
                  onClick={() => onCite(page)}
                  title={`Lihat sumber halaman ${page}`}
                >
                  p.{page}
                </button>
              </Fragment>
            ))}
          </Fragment>
        );
      })}
    </>
  );
}

const SUGGESTIONS = [
  "Apa inti dokumen?",
  "Ringkas halaman 1",
  "Topik halaman 2?",
  "Apa batasan penelitian?",
];

function StatusDot({ tone }: { tone: "ok" | "bad" | "idle" }) {
  const color =
    tone === "ok" ? "bg-ok" : tone === "bad" ? "bg-accent" : "bg-ink-3";
  return (
    <span className="relative inline-flex h-2 w-2 shrink-0" aria-hidden="true">
      {tone === "ok" && (
        <span
          className={`absolute inline-flex h-full w-full rounded-full ${color} opacity-60`}
          style={{ animation: "ping-ring 2.6s var(--ease-out) infinite" }}
        />
      )}
      <span className={`relative inline-flex h-2 w-2 rounded-full ${color}`} />
    </span>
  );
}

function Confetti({ run }: { run: boolean }) {
  if (!run) return null;
  const colors = ["#d4261c", "#1a1814", "#2e6b4b", "#7d5310"];
  const bits = Array.from({ length: 14 }, (_, i) => {
    const angle = (Math.PI * (i + 1)) / 15;
    const dist = 46 + (i % 4) * 14;
    const dx = Math.cos(angle) * dist * (i % 2 === 0 ? 1 : -1);
    const dy = -Math.sin(angle) * dist;
    return {
      dx,
      dy,
      color: colors[i % colors.length],
      delay: (i % 5) * 22,
      size: i % 3 === 0 ? 6 : 4,
    };
  });
  return (
    <span
      className="pointer-events-none absolute left-1/2 top-1/2 z-10"
      aria-hidden="true"
    >
      {bits.map((b, i) => (
        <span
          key={i}
          className="absolute rounded-[1px]"
          style={
            {
              width: b.size,
              height: b.size,
              background: b.color,
              animation: `burst 720ms var(--ease-out) ${b.delay}ms both`,
              "--dx": `${b.dx}px`,
              "--dy": `${b.dy}px`,
            } as CSSProperties
          }
        />
      ))}
    </span>
  );
}

export default function Page() {
  const [online, setOnline] = useState<boolean | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [doc, setDoc] = useState<DocInfo | null>(null);
  const [uploadState, setUploadState] = useState<
    "idle" | "uploading" | "done" | "error"
  >("idle");
  const [uploadInfo, setUploadInfo] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [confetti, setConfetti] = useState(false);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [askBusy, setAskBusy] = useState(false);
  const [highlight, setHighlight] = useState<{
    msgId: string;
    page: number;
  } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const questionInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const askAbortRef = useRef<AbortController | null>(null);
  const highlightTimer = useRef<number | null>(null);
  const confettiTimer = useRef<number | null>(null);
  const confirmTimer = useRef<number | null>(null);
  const toastTimer = useRef<number | null>(null);

  const checkStatus = useCallback(async (): Promise<void> => {
    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/health`,
        { cache: "no-store" },
        10_000,
      );
      const data = await readJson<HealthResponse>(res);
      setOnline(res.ok);
      setHealth(res.ok ? data : null);
    } catch {
      setOnline(false);
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    const kickoff = window.setTimeout(() => void checkStatus(), 0);
    const interval = window.setInterval(() => void checkStatus(), 15_000);
    return () => {
      window.clearTimeout(kickoff);
      window.clearInterval(interval);
    };
  }, [checkStatus]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    return () => {
      if (highlightTimer.current) window.clearTimeout(highlightTimer.current);
      if (confettiTimer.current) window.clearTimeout(confettiTimer.current);
      if (confirmTimer.current) window.clearTimeout(confirmTimer.current);
      if (toastTimer.current) window.clearTimeout(toastTimer.current);
    };
  }, []);

  function celebrate() {
    setConfetti(true);
    if (confettiTimer.current) window.clearTimeout(confettiTimer.current);
    confettiTimer.current = window.setTimeout(() => setConfetti(false), 900);
  }

  function showToast(text: string) {
    setToast(text);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 2400);
  }

  function armDelete() {
    setConfirmDelete(true);
    if (confirmTimer.current) window.clearTimeout(confirmTimer.current);
    confirmTimer.current = window.setTimeout(() => setConfirmDelete(false), 3000);
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || uploadState === "uploading") return;

    setUploadState("uploading");
    setUploadInfo("Mengunggah dan memproses...");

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
        setUploadState("error");
        setUploadInfo(errorDetail(data, `HTTP ${res.status}`));
        return;
      }
      setDoc({
        id: data.document_id,
        name: data.source_file,
        pages: data.pages_extracted,
        chunks: data.chunks_created,
      });
      setUploadState("done");
      setUploadInfo(
        `${data.pages_extracted} halaman, ${formatCount(data.chunks_created)} chunk`,
      );
      celebrate();
      await checkStatus();
    } catch (err) {
      setUploadState("error");
      const aborted = err instanceof DOMException && err.name === "AbortError";
      setUploadInfo(
        aborted
          ? "Upload timeout."
          : "Tidak dapat terhubung ke server.",
      );
    }
  }

  async function handleDelete() {
    if (!doc || deleting) return;
    if (confirmTimer.current) window.clearTimeout(confirmTimer.current);
    setConfirmDelete(false);
    setDeleting(true);
    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/documents/${doc.id}`,
        { method: "DELETE" },
        30_000,
      );
      const data = await readJson<DeleteResponse>(res);
      if (!res.ok || !data) {
        setUploadState("error");
        setUploadInfo(errorDetail(data, `HTTP ${res.status}`));
        await checkStatus();
        return;
      }
      setDoc(null);
      setUploadState("idle");
      setUploadInfo("");
      showToast(
        `Dokumen dihapus · ${data.deleted_chunks} chunk, ${data.deleted_files} file`,
      );
      await checkStatus();
    } catch {
      setUploadState("error");
      setUploadInfo("Tidak dapat terhubung ke server.");
    } finally {
      setDeleting(false);
    }
  }

  function pickSuggestion(text: string) {
    setQuestion(text);
    requestAnimationFrame(() => {
      const el = questionInputRef.current;
      if (!el) return;
      el.focus();
      el.setSelectionRange(el.value.length, el.value.length);
    });
  }

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || askBusy) return;

    const userId = newId();
    const replyId = newId();
    setQuestion("");
    setMessages((prev) => [
      ...prev,
      { id: userId, role: "user", content: q },
      { id: replyId, role: "assistant", content: "", state: "loading" },
    ]);
    setAskBusy(true);

    const controller = new AbortController();
    askAbortRef.current = controller;
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, REQUEST_TIMEOUT_MS);

    const finish = (patch: Partial<Message>) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === replyId ? { ...m, ...patch } : m)),
      );
    };

    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          top_k: 5,
          document_id: doc?.id ?? null,
        }),
        signal: controller.signal,
      });
      const data = await readJson<AskResponse>(res);
      if (!res.ok || !data) {
        finish({
          state: "error",
          error: true,
          content: errorDetail(data, `HTTP ${res.status}`),
        });
        return;
      }
      finish({
        state: "done",
        content: data.answer,
        sources: data.sources ?? [],
      });
    } catch (err) {
      const aborted = err instanceof DOMException && err.name === "AbortError";
      finish({
        state: "error",
        error: true,
        content: aborted
          ? timedOut
            ? "Permintaan timeout."
            : "Permintaan dihentikan."
          : "Tidak dapat terhubung ke server.",
      });
    } finally {
      clearTimeout(timer);
      if (askAbortRef.current === controller) askAbortRef.current = null;
      setAskBusy(false);
    }
  }

  function stopAsk() {
    askAbortRef.current?.abort();
  }

  function jumpToSource(msgId: string, page: number) {
    const msg = messages.find((m) => m.id === msgId);
    const si = msg?.sources?.findIndex((s) => s.page_number === page) ?? -1;
    const target =
      si >= 0 ? document.getElementById(`src-${msgId}-${si}`) : null;
    if (target) {
      target.scrollIntoView({ block: "nearest", behavior: "smooth" });
    } else {
      document
        .getElementById(`chat-${msgId}`)
        ?.scrollIntoView({ block: "start", behavior: "smooth" });
    }
    setHighlight({ msgId, page });
    if (highlightTimer.current) window.clearTimeout(highlightTimer.current);
    highlightTimer.current = window.setTimeout(() => setHighlight(null), 1800);
  }

  const apiState = online === null ? "idle" : online ? "ok" : "bad";
  const ollama = health?.ollama;
  const ollamaState: "ok" | "bad" | "idle" =
    online && ollama
      ? !ollama.reachable
        ? "bad"
        : ollama.model_available
          ? "ok"
          : "idle"
      : "idle";
  const apiText =
    online === null ? "memeriksa" : online ? "online" : "offline";
  const ollamaText =
    online === null
      ? "memeriksa"
      : !online || !ollama
        ? "menunggu"
        : !ollama.reachable
          ? "tidak aktif"
          : ollama.model_available
            ? "siap"
            : "model belum ada";

  return (
    <div className="flex min-h-dvh flex-col md:h-dvh md:overflow-hidden">
      <header className="flex h-14 shrink-0 items-center border-b border-hairline bg-surface">
        <div className="mx-auto flex h-14 w-full max-w-[1240px] items-center justify-between gap-4 px-4 sm:px-8">
          <div className="flex min-w-0 items-center gap-2.5">
            <span
              className="grid h-7 w-7 shrink-0 place-items-center rounded-md border-[1.5px] border-hairline-strong bg-ink text-surface"
              aria-hidden="true"
            >
              <FileTextIcon size={16} />
            </span>
            <h1 className="truncate text-[17px] font-semibold tracking-tight text-ink">
              DocMind-AI
            </h1>
            <span className="hidden font-mono text-xs text-ink-3 sm:inline">
              tanya-jawab PDF lokal
            </span>
          </div>

          <div className="flex items-center gap-4 font-mono text-xs text-ink-2 sm:gap-5">
            <span
              className="inline-flex items-center gap-1.5"
              title={`API lokal: ${apiText}`}
            >
              <StatusDot tone={apiState} />
              <span>API</span>
              <span className="hidden text-ink-3 md:inline">{apiText}</span>
            </span>
            <span
              className="inline-flex items-center gap-1.5"
              title={
                ollama?.model_available
                  ? `Ollama siap · ${health?.model ?? ""}`
                  : `Ollama: ${ollamaText}`
              }
            >
              <StatusDot tone={ollamaState} />
              <span>Ollama</span>
              <span className="hidden text-ink-3 md:inline">{ollamaText}</span>
            </span>
          </div>
        </div>
      </header>

      <div className="mx-auto flex min-h-0 w-full max-w-[1240px] flex-1 flex-col gap-4 p-4 sm:px-8 sm:py-6">
        {/* Jendela aplikasi */}
        <main className="panel panel-shadow anim-rise flex min-h-0 flex-1 overflow-hidden">
          {/* Sidebar dokumen */}
          <aside className="scroll-quiet flex w-[264px] shrink-0 flex-col gap-5 overflow-y-auto border-r border-hairline bg-surface p-5 max-md:hidden">
            <section className="flex flex-col gap-3">
              <h2 className="font-mono text-[11px] font-medium text-ink-3">
                Dokumen
              </h2>

              <div className="relative">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="application/pdf,.pdf"
                  disabled={uploadState === "uploading"}
                  onChange={handleUpload}
                  className="sr-only"
                  id="pdf-file"
                />
                <label
                  htmlFor="pdf-file"
                  className="btn btn-ink w-full cursor-pointer px-4 py-3 text-sm font-medium aria-disabled:pointer-events-none aria-disabled:opacity-60"
                  aria-disabled={uploadState === "uploading"}
                >
                  <UploadIcon />
                  {uploadState === "uploading" ? "Memproses..." : "Unggah PDF"}
                </label>
              </div>

              {uploadState === "uploading" && (
                <div
                  className="h-1 overflow-hidden rounded-full bg-hairline"
                  role="progressbar"
                  aria-label="Memproses PDF"
                >
                  <div className="indeterminate-bar h-full w-1/3 rounded-full bg-accent" />
                </div>
              )}

              {doc && (
                <div className="card anim-pop relative flex flex-col gap-2 p-3">
                  <Confetti run={confetti} />
                  <div className="flex items-start gap-2">
                    <span className="mt-0.5 text-ink-2">
                      <FileTextIcon size={16} />
                    </span>
                    <p
                      className="min-w-0 flex-1 break-words text-[13px] font-medium leading-snug text-ink"
                      title={doc.name}
                    >
                      {doc.name}
                    </p>
                    {!confirmDelete ? (
                      <button
                        type="button"
                        onClick={armDelete}
                        disabled={deleting || uploadState === "uploading"}
                        className="btn btn-ghost -m-1 shrink-0 p-1.5 text-ink-3 hover:text-accent-ink disabled:opacity-50"
                        aria-label={`Hapus dokumen ${doc.name}`}
                        title="Hapus dokumen"
                      >
                        <TrashIcon size={16} />
                      </button>
                    ) : null}
                  </div>
                  {confirmDelete ? (
                    <div className="anim-pop flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={handleDelete}
                        disabled={deleting}
                        className="btn btn-accent flex-1 whitespace-nowrap px-2 py-1 text-[11px] font-medium"
                      >
                        {deleting ? "Menghapus..." : "Hapus?"}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setConfirmDelete(false);
                          if (confirmTimer.current)
                            window.clearTimeout(confirmTimer.current);
                        }}
                        disabled={deleting}
                        className="btn btn-ghost px-2 py-1 text-[11px] text-ink-3"
                      >
                        Batal
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between border-t border-hairline pt-2 font-mono text-[11px] text-ink-3">
                      <span>{doc.pages} hlm</span>
                      <span>{formatCount(doc.chunks)} chunk</span>
                      <span className="inline-flex items-center gap-1 text-ok">
                        <CheckIcon size={12} />
                        siap
                      </span>
                    </div>
                  )}
                </div>
              )}

              {uploadState === "error" && (
                <p
                  className="anim-shake flex items-start gap-1.5 rounded-lg border border-accent/30 bg-accent-soft px-2.5 py-2 text-xs leading-snug text-accent-ink"
                  role="alert"
                >
                  <AlertIcon size={14} className="mt-0.5 shrink-0" />
                  <span className="break-words">{uploadInfo}</span>
                </p>
              )}
            </section>

            <div className="relative flex min-h-[240px] flex-1 flex-col overflow-hidden rounded-xl border border-hairline bg-[#ebe5d6] px-4 py-3.5">
              <div className="flex items-center justify-between font-mono text-[10px] text-ink-3">
                <span>arsip</span>
                <span>100% lokal</span>
              </div>
              <div className="flex flex-1 flex-col items-center justify-center gap-2.5 py-2">
                <div className="w-full max-w-[228px]">
                  <DocumentScannerArt />
                </div>
                <p className="whitespace-nowrap font-mono text-[10.5px] text-ink-3">
                  Pindai · potong · sitasi
                </p>
              </div>
            </div>

            <section className="flex flex-col gap-2 border-t border-hairline pt-4 font-mono text-[11px] text-ink-2">
              <div className="flex flex-col gap-1">
                <span className="flex items-center gap-2">
                  <CpuIcon size={14} className="text-ink-3" />
                  <span>Model</span>
                </span>
                <span
                  className="truncate pl-[22px] text-[10.5px] leading-snug text-ink"
                  title={health?.model}
                >
                  {health?.model ?? "—"}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <BookOpenIcon size={14} className="text-ink-3" />
                <span>Chunk</span>
                <span
                  key={health?.chunks_in_chroma ?? "empty"}
                  className="anim-pop ml-auto inline-block tabular-nums text-ink"
                >
                  {health ? formatCount(health.chunks_in_chroma) : "—"}
                </span>
              </div>
            </section>
          </aside>

          {/* Kolom percakapan */}
          <section className="flex min-h-0 min-w-0 flex-1 flex-col bg-raised">
            <div className="flex h-12 shrink-0 items-center gap-2.5 border-b border-hairline px-4 sm:px-5">
              {doc ? (
                <>
                  <FileTextIcon size={16} className="shrink-0 text-ink-2" />
                  <span className="truncate text-[13px] font-medium text-ink">
                    {doc.name}
                  </span>
                  <span className="ml-auto shrink-0 font-mono text-xs text-ink-3">
                    {doc.pages} hlm · {formatCount(doc.chunks)} chunk
                  </span>
                </>
              ) : (
                <>
                  <span className="text-[13px] font-medium text-ink">
                    Tanya jawab dokumen
                  </span>
                  <span className="ml-auto font-mono text-xs text-ink-3">
                    belum ada dokumen
                  </span>
                </>
              )}
            </div>

            {/* Mobile: tombol unggah */}
            <div className="border-b border-hairline p-3 md:hidden">
              <input
                type="file"
                accept="application/pdf,.pdf"
                disabled={uploadState === "uploading"}
                onChange={handleUpload}
                className="sr-only"
                id="pdf-file-mobile"
              />
              <label
                htmlFor="pdf-file-mobile"
                className="btn btn-ink w-full cursor-pointer px-4 py-2.5 text-sm font-medium"
                aria-disabled={uploadState === "uploading"}
              >
                <UploadIcon />
                {uploadState === "uploading" ? "Memproses..." : "Unggah PDF"}
              </label>
              {doc && uploadState !== "uploading" && (
                <div className="mt-2 flex items-center gap-2 font-mono text-[11px] text-ink-3">
                  <span className="min-w-0 flex-1 truncate">{doc.name}</span>
                  <span className="shrink-0 tabular-nums">
                    {doc.pages} hlm · {formatCount(doc.chunks)} chunk
                  </span>
                  <button
                    type="button"
                    onClick={armDelete}
                    disabled={deleting}
                    className="btn btn-ghost -my-1 -mr-1 shrink-0 p-1.5 text-ink-3 hover:text-accent-ink disabled:opacity-50"
                    aria-label={`Hapus dokumen ${doc.name}`}
                    title="Hapus dokumen"
                  >
                    <TrashIcon size={15} />
                  </button>
                </div>
              )}
              {confirmDelete && (
                <div className="anim-pop mt-2 flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={handleDelete}
                    disabled={deleting}
                    className="btn btn-accent flex-1 whitespace-nowrap px-2 py-1.5 text-[11px] font-medium"
                  >
                    {deleting ? "Menghapus..." : "Hapus dokumen?"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmDelete(false);
                      if (confirmTimer.current)
                        window.clearTimeout(confirmTimer.current);
                    }}
                    disabled={deleting}
                    className="btn btn-ghost px-2 py-1.5 text-[11px] text-ink-3"
                  >
                    Batal
                  </button>
                </div>
              )}
              {uploadState === "uploading" && (
                <div
                  className="mt-2 h-1 overflow-hidden rounded-full bg-hairline"
                  role="progressbar"
                  aria-label="Memproses PDF"
                >
                  <div className="indeterminate-bar h-full w-1/3 rounded-full bg-accent" />
                </div>
              )}
              {uploadState === "error" && (
                <p
                  className="anim-shake mt-2 flex items-start gap-1.5 rounded-lg border border-accent/30 bg-accent-soft px-2.5 py-2 text-xs text-accent-ink"
                  role="alert"
                >
                  <AlertIcon size={14} className="mt-0.5 shrink-0" />
                  <span>{uploadInfo}</span>
                </p>
              )}
            </div>

            {/* Pesan */}
            <div className="scroll-quiet flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4 sm:p-6">
              {messages.length === 0 ? (
                <div className="flex flex-1 flex-col items-center justify-center gap-5 text-center">
                  <div className="anim-fade w-full max-w-[280px] md:hidden">
                    <DocumentScannerArt />
                  </div>
                  <div className="anim-rise flex max-w-[400px] flex-col gap-1.5">
                    <h2 className="text-xl font-medium tracking-tight text-ink">
                      Tanya isi dokumen, jawaban datang dengan sitasi halaman
                    </h2>
                    <p className="text-sm leading-relaxed text-ink-2">
                      Unggah PDF di panel kiri, lalu ajukan pertanyaan. Setiap
                      klaim menunjuk halaman sumbernya.
                    </p>
                  </div>
                  <div
                    className="anim-rise flex max-w-[440px] flex-wrap justify-center gap-2"
                    style={{ animationDelay: "120ms" }}
                  >
                    {SUGGESTIONS.map((s, i) => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => pickSuggestion(s)}
                        className="anim-rise rounded-lg border border-hairline bg-surface px-3 py-1.5 text-xs text-ink-2 transition-[border-color,background-color,color,transform] duration-150 hover:-translate-y-px hover:border-hairline-strong hover:bg-white hover:text-ink active:translate-y-0"
                        style={{ animationDelay: `${160 + i * 55}ms` }}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                messages.map((m, i) => (
                  <div
                    key={m.id}
                    id={`chat-${m.id}`}
                    className={
                      m.role === "user"
                        ? "anim-rise flex justify-end"
                        : "anim-rise flex justify-start"
                    }
                    style={{ animationDelay: `${Math.min(i, 4) * 30}ms` }}
                  >
                    {m.role === "user" ? (
                      <div className="max-w-[85%] rounded-2xl rounded-tr-md border border-hairline-strong bg-ink px-3.5 py-2.5 text-sm leading-relaxed text-surface">
                        <span className="whitespace-pre-wrap break-words">
                          {m.content}
                        </span>
                      </div>
                    ) : m.state === "loading" ? (
                      <div
                        className="card flex w-full max-w-[92%] flex-col gap-2.5 p-3.5 sm:max-w-[70%]"
                        aria-label="Menunggu jawaban"
                        aria-live="polite"
                      >
                        <div className="flex items-center gap-1.5">
                          <span className="typing-dot h-1.5 w-1.5 rounded-full bg-ink-2" style={{ animationDelay: "0ms" }} />
                          <span className="typing-dot h-1.5 w-1.5 rounded-full bg-ink-2" style={{ animationDelay: "160ms" }} />
                          <span className="typing-dot h-1.5 w-1.5 rounded-full bg-ink-2" style={{ animationDelay: "320ms" }} />
                          <span className="ml-1.5 font-mono text-[11px] text-ink-3">
                            mencari konteks...
                          </span>
                        </div>
                        <div className="flex flex-col gap-2">
                          <div className="skeleton-line w-[92%]" />
                          <div className="skeleton-line w-[78%]" />
                          <div className="skeleton-line w-[56%]" />
                        </div>
                      </div>
                    ) : m.error ? (
                      <div
                        className="anim-shake card flex w-full max-w-[92%] items-start gap-2 border-accent/40 bg-accent-soft p-3.5 text-sm text-accent-ink sm:max-w-[70%]"
                        role="alert"
                      >
                        <AlertIcon size={16} className="mt-0.5 shrink-0" />
                        <div className="flex min-w-0 flex-col gap-0.5">
                          <span className="font-mono text-[11px] text-accent-ink/70">
                            Tidak ada jawaban
                          </span>
                          <span className="whitespace-pre-wrap break-words">
                            {m.content}
                          </span>
                        </div>
                      </div>
                    ) : (
                      <div className="card flex w-full flex-col gap-3 p-3.5 sm:max-w-[88%]">
                        <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-ink">
                          <AnswerBody
                            content={m.content}
                            onCite={(page) => jumpToSource(m.id, page)}
                          />
                        </p>

                        {m.sources && m.sources.length > 0 && (
                          <div className="flex flex-col gap-1.5 border-t border-hairline pt-2.5">
                            <span className="flex items-center gap-1.5 font-mono text-[11px] text-ink-3">
                              <QuoteIcon size={14} />
                              Sumber
                            </span>
                            {m.sources.map((s, si) => {
                              const active =
                                highlight?.msgId === m.id &&
                                highlight.page === s.page_number;
                              return (
                                <div
                                  key={s.chunk_id}
                                  id={`src-${m.id}-${si}`}
                                  className={`anim-slide-left flex flex-col gap-1.5 rounded-lg border p-2.5 transition-colors duration-200 ${
                                    active
                                      ? "border-accent/60 bg-accent-soft"
                                      : "border-hairline bg-surface"
                                  }`}
                                  style={{
                                    animationDelay: `${si * 50}ms`,
                                  }}
                                >
                                  <div className="flex items-center gap-2 font-mono text-[11px]">
                                    <span className="inline-flex items-center gap-1 rounded-md border border-accent/30 bg-accent-soft px-1.5 py-0.5 font-medium text-accent-ink">
                                      p.{s.page_number}
                                    </span>
                                    <span
                                      className="min-w-0 truncate text-ink-2"
                                      title={s.source_file}
                                    >
                                      {s.source_file}
                                    </span>
                                    <span
                                      className="ml-auto flex shrink-0 items-center gap-1.5 tabular-nums text-ink-3"
                                      title="Kemiripan semantik (cosine similarity)"
                                    >
                                      <span className="hidden h-1 w-9 overflow-hidden rounded-full bg-hairline sm:block">
                                        <span
                                          className="meter-fill block h-full rounded-full bg-ok"
                                          style={{
                                            width: `${Math.max(4, Math.min(100, Math.round(s.similarity * 100)))}%`,
                                            animationDelay: `${si * 50 + 140}ms`,
                                          }}
                                        />
                                      </span>
                                      {s.similarity.toFixed(2)}
                                    </span>
                                  </div>
                                  <p className="line-clamp-2 text-xs leading-relaxed text-ink-2">
                                    {s.snippet}
                                  </p>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))
              )}
              <div ref={chatEndRef} />
            </div>

            {/* Composer */}
            <form
              onSubmit={handleAsk}
              className="flex shrink-0 items-center gap-2 border-t border-hairline px-3 py-3 sm:px-4"
            >
              {messages.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setMessages([]);
                    setHighlight(null);
                  }}
                  className="btn btn-ghost inline-flex px-2 py-2 text-ink-3"
                  aria-label="Reset percakapan"
                  title="Reset percakapan"
                >
                  <RotateIcon />
                </button>
              )}
              <input
                ref={questionInputRef}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Tanya isi PDF..."
                aria-label="Pertanyaan"
                maxLength={MAX_QUESTION}
                disabled={askBusy}
                className="min-w-0 flex-1 rounded-[10px] border-[1.5px] border-hairline-strong bg-surface px-3.5 py-2.5 text-sm text-ink placeholder:text-ink-3 transition-colors duration-150 focus:border-accent focus:bg-white focus:outline-none disabled:opacity-60"
              />
              {askBusy ? (
                <button
                  type="button"
                  onClick={stopAsk}
                  className="btn btn-ink h-10 w-10 shrink-0 p-0"
                  aria-label="Hentikan"
                  title="Hentikan"
                >
                  <SquareIcon size={16} />
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!question.trim() || askBusy}
                  className="btn btn-accent h-10 w-10 shrink-0 p-0"
                  aria-label="Kirim pertanyaan"
                  title="Kirim"
                >
                  <ArrowUpIcon size={18} />
                </button>
              )}
            </form>
          </section>
        </main>

        <footer className="anim-fade hidden flex-wrap items-center justify-between gap-2 px-1 font-mono text-[11px] text-ink-3 sm:flex">
          <span>
            Berjalan sepenuhnya di mesin ini · Ollama, Chroma, e5-small
          </span>
          <span className="tabular-nums">
            {health
              ? `${formatCount(health.num_ctx)} token konteks · ${formatCount(health.chunks_in_chroma)} chunk`
              : "—"}
          </span>
        </footer>
      </div>

      {toast && (
        <div className="pointer-events-none fixed inset-x-0 bottom-6 z-50 flex justify-center px-4">
          <div
            className="anim-rise rounded-[10px] border-[1.5px] border-hairline-strong bg-ink px-4 py-2.5 font-mono text-[11.5px] text-surface"
            role="status"
            aria-live="polite"
          >
            {toast}
          </div>
        </div>
      )}
    </div>
  );
}
