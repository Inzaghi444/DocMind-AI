import re


def clean_page_text(text: str) -> str:
    """Normalisasi teks hasil ekstraksi PDF per halaman."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    # Gabungkan kata terpotong tanda hubung di akhir baris (mis. "dokumen-\ntasi" -> "dokumentasi")
    cleaned = re.sub(r"([A-Za-zÀ-ÿ])-\n([A-Za-zÀ-ÿ])", r"\1\2", cleaned)
    # Rapikan spasi/tab berlebih
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    # Hapus spasi di awal/akhir tiap baris
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    # Batasi newline kosong berlebih
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
