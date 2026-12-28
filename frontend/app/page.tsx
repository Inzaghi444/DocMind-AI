"use client";

import { useEffect, useState } from "react";

type SourceItem = {
  chunk_id: string;
  source_file: string;
  page_number: number;
  similarity: number;
  snippet: string;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export default function Page() {
  const [online, setOnline] = useState<boolean | null>(null);
  const [docId, setDocId] = useState("");
  const [fileInfo, setFileInfo] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);

  async function checkStatus() {
    try {
      const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
      setOnline(res.ok);
    } catch {
      setOnline(false);
    }
  }

  useEffect(() => {
    checkStatus();
  }, []);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setFileInfo("Mengunggah...");

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/ingest`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        setFileInfo(`Gagal: ${data.detail ?? res.status}`);
        return;
      }
      setDocId(data.document_id ?? "");
      setFileInfo(`${data.source_file} (${data.chunks_created} chunk)`);
      await checkStatus();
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
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          top_k: 3,
          document_id: docId.trim() || null,
        }),
      });
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, sources: data.sources ?? [] },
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
            <span className="border border-[#0D0D0D] bg-[#F4F3F1] px-2 py-1">RTX 2050 LOKAL</span>
            <span
              className={`border border-[#0D0D0D] px-2 py-1 ${
                online ? "bg-[#FF1E1E] text-white" : "bg-white text-[#0D0D0D]"
              }`}
            >
              {online === null ? "CEK..." : online ? "ONLINE" : "OFFLINE"}
            </span>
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
            {fileInfo && <p className="font-mono text-xs">{fileInfo}</p>}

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
                    {m.role === "user" ? "Kamu" : "Jawaban"}
                  </div>
                  <p className="whitespace-pre-wrap text-sm">{m.content}</p>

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
            </div>

            <form onSubmit={handleAsk} className="flex border-t-2 border-[#0D0D0D]">
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Tanya isi PDF..."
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
