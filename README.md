# DocMind-AI

Asisten tanya-jawab dokumen lokal berbasis RAG (Retrieval-Augmented Generation) yang berjalan sepenuhnya di mesin sendiri: PDF di-ingest → di-chunk → di-embed (multilingual-e5-small) → disimpan di Chroma → jawaban dihasilkan Ollama (qwen2.5:3b) dengan sitasi halaman.

## Struktur

- `src/ingestion/` — `pdf_loader.py` (PyMuPDF, deteksi PDF rusak/terenkripsi/scan) & `text_cleaner.py`
- `src/processing/chunker.py` — chunking per halaman dengan overlap
- `src/embeddings/embedding_model.py` — SentenceTransformer `intfloat/multilingual-e5-small` (prefix `query:`/`passage:`)
- `src/retrieval/retriever.py` — Chroma persistent (`storage/chroma`), cosine, lock untuk akses paralel
- `src/generation/rag_chain.py` — prompt + panggilan Ollama + sitasi, error terketik
- `backend/` — FastAPI (`/health`, `/ingest`, `/ask`, `/documents/{document_id}`, `/v1/models`)
- `frontend/` — Next.js 16 (App Router, Tailwind v4)
- `evaluation/` — harness evaluasi + pertanyaan uji
- `tests/` — unit test (`python -m unittest discover -s tests`)

## Prasyarat

- Python 3.11+ dan virtualenv
- Node.js 20+ (untuk frontend)
- [Ollama](https://ollama.com) dengan model default terpasang:
  `ollama pull qwen2.5:3b-instruct-q4_K_M`

## Setup Backend

```powershell
.\.venv\Scripts\Activate.ps1      # atau aktifkan venv pilihan Anda
pip install -r requirements.txt
copy .env.example .env             # opsional; sesuaikan nilai
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --env-file .env
```

Catatan:
- Model embedding & Chroma dimuat saat modul di-import; jalankan `uvicorn` dengan `--workers 1` (default) agar tidak memuat model berulang kali dan tidak bentrok akses Chroma.
- Environment backend (lihat `.env.example`):
  - `DOCMIND_ALLOWED_ORIGINS` — daftar origin CORS (default `http://localhost:3000,http://127.0.0.1:3000`)
  - `DOCMIND_MAX_UPLOAD_MB` — batas ukuran upload PDF (default `20`)
  - `DOCMIND_NUM_CTX` — ukuran context window Ollama (default `4096`); konteks prompt otomatis dipangkas agar muat

## Setup Frontend

```powershell
cd frontend
npm ci
copy .env.example .env.local       # opsional; atur NEXT_PUBLIC_API_URL bila API bukan default
npm run dev
```

Buka `http://localhost:3000`.

## Endpoint API

| Method | Path | Keterangan |
| --- | --- | --- |
| GET | `/health` | Status, model, jumlah chunk di Chroma, serta `ollama: { reachable, model_available }` |
| GET | `/v1/models` | Alias kompatibel OpenAI: daftar model Ollama (`{ object: "list", data: [{ id, object: "model", created, owned_by }] }`). Hanya daftar model; `/v1/chat/completions` tidak disediakan. Jika Ollama mati, berisi model default |
| GET | `/documents` | Daftar semua dokumen tersimpan → `{ documents: [{ document_id, source_file, pages, chunks, uploaded_at }] }`. `uploaded_at` = mtime file PDF di `data/raw/` (ISO 8601 UTC), atau epoch 0 bila file sudah dihapus |
| POST | `/ingest` | Upload `multipart/form-data` field `file` (`.pdf`, ≤ `DOCMIND_MAX_UPLOAD_MB`) |
| POST | `/ask` | Body JSON `{ question, top_k?, document_id? }` → `{ answer, sources, model }` |
| DELETE | `/documents/{document_id}` | Hapus chunk di Chroma + file raw/processed/chunks milik dokumen (`document_id` = 12 hex) |

Kode status penting: `400` file bukan PDF / PDF rusak / kosong, `404` dokumen tidak ditemukan (DELETE), `413` upload terlalu besar, `422` PDF terenkripsi atau scan tanpa teks, `503` Ollama tidak dapat dihubungi atau vector store gagal, `502` respons Ollama tidak valid.

Catatan perilaku:
- Upload disimpan sebagai `data/raw/{document_id}_{nama}.pdf` (nama di-sanitasi); nomor `document_id` = SHA-256 isi file (12 hex) sehingga upload ulang konten yang sama bersifat idempoten.
- Pertanyaan dengan pertanyaan di atas 2000 karakter atau kosong ditolak `422`; jawaban di `SYSTEM_PROMPT` diinstruksikan menganggap isi dokumen sebagai data, bukan perintah.
- Retrieval membuang chunk dengan cosine similarity < `0.25` (default `DEFAULT_MIN_SIMILARITY` di `src/retrieval/retriever.py`); jika tidak ada chunk yang lolos, API menjawab "Informasi tersebut tidak ditemukan di dokumen." tanpa memanggil Ollama.
- `top_k` default `5` (maks 12). Jika jawaban akhir tetap berupa penolakan ("Informasi tersebut tidak ditemukan di dokumen."), `sources` dikosongkan agar UI tidak menampilkan kartu sumber yang tidak dipakai.
- Pertanyaan inti/ringkasan dokumen (mis. "Apa inti dokumen?", "ringkasan dokumen") untuk `document_id` tertentu memakai konteks struktural: chunk `ABSTRAK`/`ABSTRACT` + halaman `PENDAHULUAN`/`BAB I` + judul (dideteksi saat ingest oleh `src/processing/sections.py`), lalu digabung dengan hasil retrieval semantik. Dokumen lama tanpa metadata `section` memakai retrieval biasa sampai di-ingest ulang.
- Pertanyaan yang menyebut nomor halaman eksplisit (mis. "jelaskan halaman 20", "Apa isi halaman 4?", "ringkas halaman 1", "page 12", "hlm. 3", "p.4") untuk `document_id` tertentu dijawab dari **chunk halaman itu saja** (`extract_page_reference` + `_ask_page` di `src/generation/rag_chain.py`), bukan hasil retrieval semantik biasa yang bisa mengambil halaman lain. Bila user minta "detail"/"lebih lanjut" dan isi halaman minim (≤ 1 chunk), konteks diperluas dengan chunk halaman berikutnya (maks +2 halaman) agar model punya bahan. Bila halaman tidak ada isinya atau `document_id` tidak dikirim, kembali ke retrieval biasa.
- Konteks prompt dipangkas otomatis agar muat dalam `num_ctx` (estimasi konservatif ~3 karakter/token).
- **Batasan**: pertanyaan negatif ("Apa yang tidak dibahas?", "Topik apa yang tidak ada?") tidak didukung. Model hanya boleh menjawab dari konteks yang ada, jadi untuk menyatakan sesuatu *tidak* dibahas ia butuh pengetahuan luar (dilarang prompt) → wajar dijawab "Informasi tersebut tidak ditemukan di dokumen.". Karena itu saran pertanyaan di UI memakai bentuk positif ("Apa batasan penelitian?"), bukan negatif. Kalau nanti ingin mendukung, opsinya: konteks seluruh dokumen (mahal) atau jawaban heuristik berbasis daftar section.

## Fitur UI: daftar dokumen & riwayat chat

- **Daftar dokumen** di sidebar diambil dari `GET /documents`. Klik item untuk menjadikannya dokumen aktif (chat memakai `document_id` itu); tombol tempat sampah menghapus dokumen (konfirmasi 2 langkah) sekaligus menghapus riwayat chat lokalnya. Di layar kecil, pemilih dokumen berupa dropdown di bawah tombol unggah.
- **Riwayat chat** disimpan di `localStorage` browser per dokumen dengan key `docmind:chat:<document_id>` (chat tanpa dokumen: `docmind:chat:__no_doc__`), maksimal 200 pesan terakhir per dokumen. Riwayat dimuat ulang saat dokumen dipilih/di-refresh; dokumen aktif terakhir tidak disimpan permanen (default tanpa dokumen).
- Tombol **Chat baru** (header percakapan / ikon reset di composer) mengosongkan riwayat chat dokumen aktif.
- Riwayat chat hanya ada di browser ini (tidak tersinkron antar perangkat); daftar dokumen dan isi vektor tetap di backend lokal.

## Test & Evaluasi

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe evaluation\run_eval.py
```

Evaluasi menulis hasil per pertanyaan ke `evaluation/results/rag_eval_baseline.json` dan ringkasan metrik (`pass_rate`, `refusal_accuracy`, `false_refusal_rate`, `citation_hit_rate`, `avg_latency_ms`) ke `evaluation/results/rag_eval_summary.json`. Jangan menjalankan evaluasi bersamaan dengan server yang sedang meng-ingest, karena keduanya membuka `storage/chroma` yang sama.

## Batasan

- Model embedding `multilingual-e5-small` punya batas efektif 512 token; chunk yang lebih panjang dari itu terpotong saat embedding (chunking default 1800 karakter sudah memadai untuk teks Indonesia tetapi bisa mendekati batas ini).
- Model dimuat di import-time dan dijalankan lokal; request `/ingest` dan `/ask` berjalan di threadpool dan diserialisasi agar aman.
- Ollama default `num_ctx=4096` (ubah via `DOCMIND_NUM_CTX`); jika diturunkan, budget konteks akan memangkas jumlah/panjang chunk yang dikirim ke LLM.
