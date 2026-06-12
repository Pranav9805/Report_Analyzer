"""
build_kb.py — Batch ingest all PDFs/TXTs from the data/ folder into the FAISS KB.
Now with automatic OCR fallback for scanned PDFs.
"""

import os
import sys
import argparse
import io
from PyPDF2 import PdfReader
from pdf2image import convert_from_bytes
import pytesseract
from rag_engine import MedicalRAGEngine, load_manifest

# 🔹 Set this for Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ── Category auto-detection ─────────────────────────────────────────────
CATEGORY_RULES = [
    (["harrison", "internal medicine", "cecil"],          "medical_reference"),
    (["merck", "manual"],                                 "medical_reference"),
    (["drug", "pharmacol", "medication", "prescri"],      "drug_reference"),
    (["lab", "laboratory", "reference range", "pathol"],  "lab_reference"),
    (["guideline", "who", "protocol", "standard"],        "clinical_guidelines"),
    (["cardio", "heart", "ecg"],                          "cardiology"),
    (["endo", "diabetes", "thyroid", "hormone"],          "endocrinology"),
]

def guess_category(filename: str) -> str:
    fname_lower = filename.lower()
    for keywords, category in CATEGORY_RULES:
        if any(kw in fname_lower for kw in keywords):
            return category
    return "medical_reference"


# ────────────────────────────────────────────────────────────────────────
# 🔥 TEXT EXTRACTION WITH OCR (IN BUILD FILE)
# ────────────────────────────────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    text = ""

    # 1️⃣ Try normal extraction
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except:
        pass

    if text.strip():
        return text

    print("     ⚠ No text layer found. Running OCR...")

    # 2️⃣ OCR fallback
    try:
        images = convert_from_bytes(file_bytes)
        for img in images:
            text += pytesseract.image_to_string(img)
    except Exception as e:
        print(f"     ❌ OCR failed: {e}")
        return ""

    return text.strip()


# ────────────────────────────────────────────────────────────────────────
def build_kb(data_dir: str, ollama_url: str, embed_model: str = "all-MiniLM-L6-v2", batch_size: int = 64):

    print(f"\n🏥 Medical RAG Knowledge Base Builder")
    print(f"   Data directory : {data_dir}")
    print(f"   Ollama URL     : {ollama_url}")
    print(f"   Embed model    : {embed_model}")
    print(f"   Batch size     : {batch_size}\n")

    if not os.path.exists(data_dir):
        print(f"❌ Data directory not found: {data_dir}")
        sys.exit(1)

    supported = (".pdf", ".txt", ".md")
    files = [
        f for f in sorted(os.listdir(data_dir))
        if f.lower().endswith(supported) and not f.startswith(".")
    ]

    if not files:
        print(f"⚠️ No files found in {data_dir}")
        sys.exit(0)

    print(f"📁 Found {len(files)} file(s) to process:\n")
    for f in files:
        size_mb = os.path.getsize(os.path.join(data_dir, f)) / (1024 * 1024)
        print(f"   • {f:<50} {size_mb:5.1f} MB  [{guess_category(f)}]")
    print()

    rag = MedicalRAGEngine(ollama_url=ollama_url, embed_model=embed_model, batch_size=batch_size)

    if not rag.check_embed_available():
        print("❌ Embedding model not available.")
        sys.exit(1)

    print("✅ Embedding model ready.\n")

    manifest = load_manifest()
    already_indexed = {info["filename"] for info in manifest.get("files", {}).values()}
    if already_indexed:
        print(f"ℹ️ Already in KB: {', '.join(already_indexed)}\n")

    total_chunks_added = 0

    for i, filename in enumerate(files, 1):
        filepath = os.path.join(data_dir, filename)
        category = guess_category(filename)

        print(f"[{i}/{len(files)}] 📖 {filename}")

        with open(filepath, "rb") as f:
            file_bytes = f.read()

        # 🔥 Pre-extract text if PDF
        if filename.lower().endswith(".pdf"):
            text = extract_text_from_pdf(file_bytes)

            if not text:
                print("     ❌ Could not extract text from PDF.")
                continue

            # Convert extracted text into bytes
            file_bytes = text.encode("utf-8")
            filename = filename.replace(".pdf", ".txt")

        def progress_cb(current, total, msg):
            bar_len = 30
            filled = int(bar_len * current / total)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(f"\r     [{bar}] {current}/{total} chunks", end="", flush=True)

        result = rag.add_document_to_kb(
            file_bytes=file_bytes,
            filename=filename,
            category=category,
            progress_callback=progress_cb,
        )

        print()

        if result.get("error"):
            print(f"     ❌ Error: {result['error']}")
        elif result.get("skipped"):
            print(f"     ⏭️ Skipped: {result.get('reason')}")
        else:
            chunks = result["chunks_added"]
            total = result.get("total_kb_chunks", "?")
            print(f"     ✅ {chunks:,} chunks added (KB total: {total:,})")
            total_chunks_added += chunks

        print()

    print("=" * 60)
    print("✅ Done!")
    print(f"   Chunks added: {total_chunks_added:,}")
    print("   FAISS index saved to: medical_kb.faiss")
    print("   Manifest saved to: medical_kb_manifest.json")
    print("\n🚀 Run: streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", default=64, type=int)
    args = parser.parse_args()

    build_kb(
        data_dir=args.data_dir,
        ollama_url=args.ollama_url,
        embed_model=args.embed_model,
        batch_size=args.batch_size,
    )