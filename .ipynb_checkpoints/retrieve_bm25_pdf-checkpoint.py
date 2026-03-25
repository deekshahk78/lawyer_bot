from pyserini.search.lucene import LuceneSearcher
import json

IDX = "indexes/bm25_pdf"
searcher = LuceneSearcher(IDX)

# load metadata (for page numbers)
id2meta = {}
with open("collection_pdf.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        id2meta[d["id"]] = d.get("meta", {})

def ask(query, k=5):
    hits = searcher.search(query, k=k)
    if not hits:
        print("No results.")
        return
    for i, h in enumerate(hits, 1):
        did = h.docid
        meta = id2meta.get(did, {})
        page = meta.get("page_start", "?")
        raw = searcher.doc(did).raw().replace("\n"," ")
        print(f"\n[{i}] score={h.score:.2f}  id={did}  (page {page})")
        print(raw[:500], "...")

if __name__ == "__main__":
    print("Type a question and press Enter (Ctrl+C to exit).")
    while True:
        q = input("\nQ> ")
        ask(q, k=5)