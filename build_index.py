"""Project 2 - Step 2: PDFs padho -> chunks banao -> embed karo -> index folder mein save karo.

Har chunk ek hi page ka hota hai, isliye baad mein jawab ke saath SAHI PAGE NUMBER bata sakte hain.

Chalana:
    pip install pypdf fastembed numpy
    python build_index.py            # chunk size 1000 -> index_1000/
    python build_index.py 500        # chunk size 500  -> index_500/   (eval ke din ek cheez badalne ke liye)

Pehli baar chalane par chhota embedding model (~130 MB) internet se utarta hai. Free hai.

Banega (index_<size>/ mein):
    chunks.json       har chunk: id, file, page, text
    embeddings.npy    har chunk ka vector (numpy)
"""
import json
import os
import re
import sys
import time

import numpy as np
from pypdf import PdfReader

PDF_DIR = "rag_pdfs"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
OVERLAP = 150        # chunk ke beech thoda overlap, taaki baat beech mein na kate
MIN_CHARS = 80       # isse chhota chunk (header/footer jaisa) chhod do
BATCH = 32


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    pieces, start = [], 0
    while start < len(text):
        end = start + size
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return pieces


def load_chunks(pdf_dir: str, size: int) -> list[dict]:
    chunks = []
    for name in sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")):
        try:
            reader = PdfReader(os.path.join(pdf_dir, name))
        except Exception as err:
            print(f"  SKIP {name}: {err}")
            continue
        before = len(chunks)
        for page_no, page in enumerate(reader.pages, start=1):
            text = clean(page.extract_text() or "")
            for piece in split_text(text, size, OVERLAP):
                if len(piece) >= MIN_CHARS:
                    chunks.append({"id": len(chunks), "file": name, "page": page_no, "text": piece})
        print(f"  {name[:50]:<50} {len(reader.pages):>4} pages -> {len(chunks) - before:>5} chunks")
    return chunks


def embed_all(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding  # yahin import: pehle PDF padh ke dikha den

    model = TextEmbedding(model_name=MODEL_NAME)
    vectors = []
    start = time.time()
    for i in range(0, len(texts), BATCH):
        vectors.extend(model.embed(texts[i:i + BATCH]))
        done = min(i + BATCH, len(texts))
        print(f"  embed: {done}/{len(texts)}  ({time.time() - start:.0f} sec)", end="\r")
    print()
    matrix = np.array(vectors, dtype="float32")
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)  # cosine ke liye normalize
    return matrix


def main():
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    out_dir = f"index_{size}"
    print(f"PDF padh raha hoon ({PDF_DIR}/), chunk size {size}, overlap {OVERLAP}")
    chunks = load_chunks(PDF_DIR, size)
    print(f"\nKul chunks: {len(chunks)}")
    if not chunks:
        print("Koi chunk nahi bana. PDF folder ya naam check karo.")
        return

    matrix = embed_all([c["text"] for c in chunks])

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    np.save(os.path.join(out_dir, "embeddings.npy"), matrix)
    print(f"Bana: {out_dir}/chunks.json, {out_dir}/embeddings.npy  (vectors: {matrix.shape})")


if __name__ == "__main__":
    main()