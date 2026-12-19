"""Project 2 - Step 3: sawaal pucho -> top 3 chunks -> Groq jawab + file/page number.

Chalana:
    python ask.py "Can ITC be claimed if supplier has not filed GSTR-1?"
    python ask.py                     # bina sawaal ke: loop mein poochhte raho (khatam: Enter)
    python ask.py "sawaal" 500        # index_500 use karne ke liye (baad ke din)
.env mein GROQ_API_KEY chahiye (wahi jo Project 1 mein hai).
"""
import json
import sys

import numpy as np
from dotenv import load_dotenv

MODEL_EMBED = "BAAI/bge-small-en-v1.5"
MODEL_LLM = "openai/gpt-oss-120b"
TOP_K = 5

load_dotenv()


def load_index(size: int):
    with open(f"index_{size}/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks, np.load(f"index_{size}/embeddings.npy")


def get_embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=MODEL_EMBED)


def retrieve(question, embedder, chunks, matrix, k=TOP_K):
    q = np.array(list(embedder.embed([question]))[0], dtype="float32")
    q /= np.linalg.norm(q)
    scores = matrix @ q
    best = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in best]


def answer(question, hits):
    from groq import Groq
    context = "\n\n".join(
        f"[Source {n}: {c['file']}, page {c['page']}]\n{c['text']}" for n, (c, _) in enumerate(hits, 1)
    )
    prompt = (
        "Answer the question ONLY from the sources below. Cite as (file, page). "
        "If the sources do not contain the answer, say exactly: 'Not found in the documents.' "
        "Do not guess.\n\n" + context + f"\n\nQuestion: {question}"
    )
    resp = Groq().chat.completions.create(
        model=MODEL_LLM, temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content.strip()


def run(question, embedder, chunks, matrix):
    hits = retrieve(question, embedder, chunks, matrix)
    print("\nTOP 3 chunks:")
    for n, (c, s) in enumerate(hits, 1):
        print(f"  {n}. score {s:.3f} | {c['file'][:40]} | page {c['page']}")
    print("\nJAWAB:")
    print(answer(question, hits))
    print("-" * 60)


def main():
    args = sys.argv[1:]
    size = int(args[1]) if len(args) > 1 else 1000
    chunks, matrix = load_index(size)
    embedder = get_embedder()
    if args:
        run(args[0], embedder, chunks, matrix)
        return
    while True:
        q = input("\nSawaal (Enter = band): ").strip()
        if not q:
            break
        run(q, embedder, chunks, matrix)


if __name__ == "__main__":
    main()