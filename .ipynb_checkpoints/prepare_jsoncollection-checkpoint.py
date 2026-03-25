import json, pathlib
pathlib.Path("jcollection").mkdir(exist_ok=True)
with open("collection_pdf.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        with open(f"jcollection/{d['id']}.json","w",encoding="utf-8") as o:
            json.dump({"id": d["id"], "contents": d["contents"]}, o, ensure_ascii=False)
print("Prepared jcollection/")