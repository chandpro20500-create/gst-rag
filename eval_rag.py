"""Project 2 - Step 4: retrieval eval. 30 sawaal, sahi (file, page) pehle se likha hua -> hit@1, hit@3, MRR.

Groq ko BULATA NAHI (free + tez). Sirf check karta hai: top 3 chunks mein sahi page aaya ya nahi.

questions.csv (Excel ya Notepad mein banao, pehli line header):
    question,file,pages,tag,alt
    "Sawaal yahan?",faq-on-gst,102|103,date
  - file : PDF ke naam ka koi bhi hissa (jaise faq-on-gst, gstr9, ITC Rules)
  - pages: PDF viewer ka page number (upar toolbar mein jo 102 / 223 dikhta hai), sahi page. Do page ho to 102|103
  - alt  : (optional) doosre sahi jawab, format  file:page|page;file:page   jaise  final-gst-fq:240|241;faq-on-gst:45
  - tag  : apni marzi ka label (date, limit, form, ...), report mein tag ke hisaab se score aayega. Khali chhod sakte ho.

Chalana:
    python eval_rag.py              # index_1000 par
    python eval_rag.py 500          # index_500 par (chunk size 500 ke baad)
Output: terminal mein score + eval_results_<size>.csv (har sawaal ka top 3 aur HIT/MISS)
"""
import csv
import sys

from ask import get_embedder, load_index, retrieve

K = 5   # hit@1, hit@3, hit@5 sab ek saath naapte hain


def read_questions(path="questions.csv"):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            q = (r.get("question") or "").strip()
            if not q:
                continue
            pages = {int(p) for p in (r.get("pages") or "").replace(";", "|").split("|") if p.strip()}
            answers = [((r.get("file") or "").strip().lower(), pages)]
            for part in (r.get("alt") or "").split(";"):
                if ":" in part:
                    f_, p_ = part.split(":", 1)
                    answers.append((f_.strip().lower(), {int(x) for x in p_.split("|") if x.strip()}))
            rows.append({"q": q, "file": (r.get("file") or "").strip().lower(), "pages": pages,
                         "answers": answers, "tag": (r.get("tag") or "").strip() or "-"})
    return rows


def is_hit(chunk, item):
    return any(f in chunk["file"].lower() and chunk["page"] in p for f, p in item["answers"])


def main():
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    items = read_questions()
    chunks, matrix = load_index(size)
    embedder = get_embedder()

    out, by_tag = [], {}
    for it in items:
        hits = retrieve(it["q"], embedder, chunks, matrix, k=K)
        rank = next((n for n, (c, _) in enumerate(hits, 1) if is_hit(c, it)), None)
        out.append((it, hits, rank))
        t = by_tag.setdefault(it["tag"], [0, 0])
        t[0] += 1
        t[1] += rank is not None and rank <= 3

    n = len(out)
    h1 = sum(1 for _, _, r in out if r == 1)
    h3 = sum(1 for _, _, r in out if r is not None and r <= 3)
    h5 = sum(1 for _, _, r in out if r is not None)
    mrr = sum(1 / r for _, _, r in out if r) / n

    print(f"\nIndex: index_{size}  | sawaal: {n}")
    print(f"hit@1 = {h1}/{n} = {h1 / n:.0%}")
    print(f"hit@3 = {h3}/{n} = {h3 / n:.0%}")
    print(f"hit@5 = {h5}/{n} = {h5 / n:.0%}")
    print(f"MRR   = {mrr:.3f}")
    print("\nTag ke hisaab se hit@3:")
    for tag, (tot, ok) in sorted(by_tag.items()):
        print(f"  {tag:<12} {ok}/{tot}")
    print("\nMISS wale sawaal (top 3 mein nahi):")
    for it, hits, rank in out:
        if rank is None or rank > 3:
            top = " | ".join(f"{c['file'][:18]} p{c['page']}" for c, _ in hits[:3])
            print(f"  - {it['q'][:70]}\n      sahi: {it['file']} p{sorted(it['pages'])}   mila: {top}")

    with open(f"eval_results_{size}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "tag", "sahi_file", "sahi_pages", "result", "rank", "top1", "top2", "top3", "top4", "top5"])
        for it, hits, rank in out:
            tops = [f"{c['file'][:25]} p{c['page']} ({s:.2f})" for c, s in hits]
            w.writerow([it["q"], it["tag"], it["file"], "|".join(map(str, sorted(it["pages"]))),
                        "HIT" if rank and rank <= 3 else "MISS", rank or "", *tops])
    print(f"\nSaved: eval_results_{size}.csv")


if __name__ == "__main__":
    main()