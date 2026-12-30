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

type DocumentItem = {
  document_id: string;
  source_file: string;
  pages: number;
  chunks: number;
  uploaded_at: string;
};

type DocumentListResponse = {
  documents: DocumentItem[];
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

function formatDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime()) || d.getTime() === 0) return "—";
  return d.toLocaleDateString("id-ID", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

// Riwayat chat disimpan di localStorage per document_id (Opsi 3: chat lokal,
// daftar dokumen dari backend).
const CHAT_STORAGE_PREFIX = "docmind:chat:";
const MAX_STORED_MESSAGES = 200;

function chatStorageKey(documentId: string | null): string {
  return `${CHAT_STORAGE_PREFIX}${documentId ?? "__no_doc__"}`;
}

function loadStoredMessages(documentId: string | null): Message[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(chatStorageKey(documentId));
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (m): m is Message =>
          !!m &&
          typeof m === "object" &&
          typeof (m as Message).id === "string" &&
          (((m as Message).role === "user") ||
            (m as Message).role === "assistant") &&
          typeof (m as Message).content === "string",
      )
      .map((m) => ({ ...m, state: m.state === "loading" ? "done" : m.state }))
      .slice(-MAX_STORED_MESSAGES);
  } catch {
    return [];
  }
}

function saveStoredMessages(
  documentId: string | null,
  messages: Message[],
): void {
  if (typeof window === "undefined") return;
  try {
    const key = chatStorageKey(documentId);
    if (messages.length === 0) {
      window.localStorage.removeItem(key);
      return;
    }
    const slim = messages
      .filter((m) => m.state !== "loading")
      .slice(-MAX_STORED_MESSAGES);
    window.localStorage.setItem(key, JSON.stringify(slim));
  } catch {
    // localStorage penuh / diblokir: riwayat tidak tersimpan, chat tetap jalan.
  }
}

function clearStoredChat(documentId: string | null): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.removeItem(chatStorageKey(documentId));
  } catch {
    // ignore
  }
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
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [uploadState, setUploadState] = useState<
    "idle" | "uploading" | "done" | "error"
  >("idle");
  const [uploadInfo, setUploadInfo] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [confetti, setConfetti] = useState(false);
  const [question, setQuestion] = useState("");
  const [askBusy, setAskBusy] = useState(false);
  const [highlight, setHighlight] = useState<{
    msgId: string;
    page: number;
  } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const questionInputRef = useRef<HTMLInputElement | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const askAbortRef = useRef<AbortController | null>(null);
  const highlightTimer = useRef<number | null>(null);
  const confettiTimer = useRef<number | null>(null);
  const confirmTimer = useRef<number | null>(null);
  const toastTimer = useRef<number | null>(null);
  // Menandai riwayat chat sudah dimuat dari localStorage; mencegah effect
  // penyimpan menimpa riwayat dengan state kosong sebelum hidrasi selesai.
  const hydratedRef = useRef(false);

  const selectedDoc = documents.find((d) => d.document_id === selectedDocId) ?? null;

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

  const loadDocuments = useCallback(async (): Promise<DocumentItem[]> => {
    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/documents`,
        { cache: "no-store" },
        10_000,
      );
      const data = await readJson<DocumentListResponse>(res);
      if (!res.ok || !data) return [];
      setDocuments(data.documents ?? []);
      return data.documents ?? [];
    } catch {
      return [];
    }
  }, []);

  useEffect(() => {
    const kickoff = window.setTimeout(() => {
      void checkStatus();
      void loadDocuments();
      // Hidrasi riwayat chat tanpa-dokumen setelah mount (hindari hydration
      // mismatch SSR vs localStorage).
      setMessages(loadStoredMessages(null));
      hydratedRef.current = true;
    }, 0);
    const interval = window.setInterval(() => void checkStatus(), 15_000);
    return () => {
      window.clearTimeout(kickoff);
      window.clearInterval(interval);
    };
  }, [checkStatus, loadDocuments]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [messages]);

  // Simpan riwayat chat tiap kali berubah. Saat berpindah dokumen, `messages`
  // dan `selectedDocId` di-update bersamaan di handler (lihat selectDocument)
  // sehingga effect ini tidak pernah menulis riwayat ke dokumen yang salah.
  useEffect(() => {
    if (!hydratedRef.current) return;
    if (messages.some((m) => m.state === "loading")) return;
    saveStoredMessages(selectedDocId, messages);
  }, [messages, selectedDocId]);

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

  function armDelete(documentId: string) {
    setConfirmDelete(documentId);
    if (confirmTimer.current) window.clearTimeout(confirmTimer.current);
    confirmTimer.current = window.setTimeout(() => setConfirmDelete(null), 3000);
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
      setUploadState("done");
      setUploadInfo(
        `${data.pages_extracted} halaman, ${formatCount(data.chunks_created)} chunk`,
      );
      celebrate();
      await Promise.all([checkStatus(), loadDocuments()]);
      selectDocument(data.document_id);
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

  async function handleDelete(documentId: string) {
    if (deleting) return;
    if (confirmTimer.current) window.clearTimeout(confirmTimer.current);
    setConfirmDelete(null);
    setDeleting(true);
    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/documents/${documentId}`,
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
      clearStoredChat(documentId);
      if (selectedDocId === documentId) {
        setSelectedDocId(null);
        setMessages(loadStoredMessages(null));
        setHighlight(null);
      }
      setUploadState("idle");
      setUploadInfo("");
      showToast(
        `Dokumen dihapus · ${data.deleted_chunks} chunk, ${data.deleted_files} file`,
      );
      await Promise.all([checkStatus(), loadDocuments()]);
    } catch {
      setUploadState("error");
      setUploadInfo("Tidak dapat terhubung ke server.");
    } finally {
      setDeleting(false);
    }
  }

  function startNewChat() {
    // Kosongkan state dulu; effect penyimpan akan menghapus key localStorage
    // saat messages jadi array kosong (menghapus di sini bisa tertimpa effect).
    setMessages([]);
    setHighlight(null);
  }

  function selectDocument(documentId: string | null) {
    if (documentId === selectedDocId) return;
    setSelectedDocId(documentId);
    setMessages(loadStoredMessages(documentId));
    setHighlight(null);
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
          document_id: selectedDocId,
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

              {uploadState === "error" && (
                <p
                  className="anim-shake flex items-start gap-1.5 rounded-lg border border-accent/30 bg-accent-soft px-2.5 py-2 text-xs leading-snug text-accent-ink"
                  role="alert"
                >
                  <AlertIcon size={14} className="mt-0.5 shrink-0" />
                  <span className="break-words">{uploadInfo}</span>
                </p>
              )}

              {documents.length > 0 ? (
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between font-mono text-[10px] text-ink-3">
                    <span>tersimpan</span>
                    <span className="tabular-nums">{documents.length}</span>
                  </div>
                  <ul className="flex flex-col gap-1.5">
                    {documents.map((d) => {
                      const active = selectedDocId === d.document_id;
                      const confirming = confirmDelete === d.document_id;
                      return (
                        <li
                          key={d.document_id}
                          className={`anim-pop relative rounded-[10px] border-[1.5px] transition-[border-color,background-color,box-shadow] duration-150 ${
                            active
                              ? "border-hairline-strong bg-raised shadow-[2px_2px_0_var(--ink)]"
                              : "border-hairline bg-surface hover:border-hairline-strong"
                          }`}
                        >
                          {active && <Confetti run={confetti} />}
                          {confirming ? (
                            <div className="flex flex-col gap-1.5 p-2.5">
                              <p
                                className="break-words text-[12px] font-medium leading-snug text-ink"
                                title={d.source_file}
                              >
                                {d.source_file}
                              </p>
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() => void handleDelete(d.document_id)}
                                  disabled={deleting}
                                  className="btn btn-accent flex-1 whitespace-nowrap px-2 py-1 text-[11px] font-medium"
                                >
                                  {deleting ? "Menghapus..." : "Hapus?"}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    setConfirmDelete(null);
                                    if (confirmTimer.current)
                                      window.clearTimeout(confirmTimer.current);
                                  }}
                                  disabled={deleting}
                                  className="btn btn-ghost px-2 py-1 text-[11px] text-ink-3"
                                >
                                  Batal
                                </button>
                              </div>
                            </div>
                          ) : (
                            <div className="flex items-start gap-1 p-2">
                              <button
                                type="button"
                                onClick={() => selectDocument(d.document_id)}
                                disabled={askBusy || uploadState === "uploading"}
                                aria-pressed={active}
                                className="flex min-w-0 flex-1 flex-col gap-0.5 text-left disabled:opacity-60"
                                title={d.source_file}
                              >
                                <span className="line-clamp-2 break-words text-[12.5px] font-medium leading-snug text-ink">
                                  {d.source_file}
                                </span>
                                <span className="flex flex-wrap items-center gap-1.5 font-mono text-[10.5px] text-ink-3">
                                  <span className="tabular-nums">{d.pages} hlm</span>
                                  <span aria-hidden="true">·</span>
                                  <span className="tabular-nums">
                                    {formatCount(d.chunks)} chunk
                                  </span>
                                </span>
                                {active && (
                                  <span className="inline-flex items-center gap-1 font-mono text-[10px] text-ok">
                                    <CheckIcon size={11} />
                                    aktif · {formatDate(d.uploaded_at)}
                                  </span>
                                )}
                              </button>
                              <button
                                type="button"
                                onClick={() => armDelete(d.document_id)}
                                disabled={
                                  deleting || askBusy || uploadState === "uploading"
                                }
                                className="btn btn-ghost -m-0.5 shrink-0 p-1.5 text-ink-3 hover:text-accent-ink disabled:opacity-50"
                                aria-label={`Hapus dokumen ${d.source_file}`}
                                title="Hapus dokumen"
                              >
                                <TrashIcon size={14} />
                              </button>
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ) : (
                <p className="rounded-lg border border-dashed border-hairline px-2.5 py-2 font-mono text-[10.5px] leading-snug text-ink-3">
                  Belum ada dokumen tersimpan.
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
              {selectedDoc ? (
                <>
                  <FileTextIcon size={16} className="shrink-0 text-ink-2" />
                  <span className="truncate text-[13px] font-medium text-ink">
                    {selectedDoc.source_file}
                  </span>
                  <span className="ml-auto hidden shrink-0 font-mono text-xs text-ink-3 sm:inline">
                    {selectedDoc.pages} hlm ·{" "}
                    {formatCount(selectedDoc.chunks)} chunk
                  </span>
                  {messages.length > 0 && (
                    <button
                      type="button"
                      onClick={startNewChat}
                      disabled={askBusy}
                      className="btn btn-ghost shrink-0 px-2 py-1 font-mono text-[11px] text-ink-3 disabled:opacity-50"
                      title="Mulai percakapan baru (hapus riwayat chat dokumen ini)"
                    >
                      Chat baru
                    </button>
                  )}
                </>
              ) : (
                <>
                  <span className="text-[13px] font-medium text-ink">
                    Tanya jawab dokumen
                  </span>
                  <span className="ml-auto font-mono text-xs text-ink-3">
                    {documents.length > 0
                      ? "pilih dokumen di kiri"
                      : "belum ada dokumen"}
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
              {documents.length > 0 && uploadState !== "uploading" && (
                <div className="mt-2 flex items-center gap-1.5">
                  <select
                    value={selectedDocId ?? ""}
                    onChange={(e) => selectDocument(e.target.value || null)}
                    disabled={askBusy}
                    aria-label="Pilih dokumen"
                    className="min-w-0 flex-1 rounded-[10px] border-[1.5px] border-hairline-strong bg-surface px-2.5 py-2 text-xs text-ink focus:border-accent focus:outline-none disabled:opacity-60"
                  >
                    <option value="">— pilih dokumen —</option>
                    {documents.map((d) => (
                      <option key={d.document_id} value={d.document_id}>
                        {d.source_file} · {d.pages} hlm
                      </option>
                    ))}
                  </select>
                  {selectedDoc && (
                    <button
                      type="button"
                      onClick={() => armDelete(selectedDoc.document_id)}
                      disabled={deleting}
                      className="btn btn-ghost shrink-0 p-1.5 text-ink-3 hover:text-accent-ink disabled:opacity-50"
                      aria-label={`Hapus dokumen ${selectedDoc.source_file}`}
                      title="Hapus dokumen"
                    >
                      <TrashIcon size={15} />
                    </button>
                  )}
                </div>
              )}
              {confirmDelete && selectedDoc && (
                <div className="anim-pop mt-2 flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => void handleDelete(selectedDoc.document_id)}
                    disabled={deleting}
                    className="btn btn-accent flex-1 whitespace-nowrap px-2 py-1.5 text-[11px] font-medium"
                  >
                    {deleting ? "Menghapus..." : "Hapus dokumen?"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmDelete(null);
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

                        {m.sources &&
                          m.sources.length > 0 &&
                          !/tidak ditemukan di dokumen/i.test(m.content) && (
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
                  onClick={startNewChat}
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
