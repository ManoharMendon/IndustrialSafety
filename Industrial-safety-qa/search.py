import sqlite3, numpy as np, faiss, re
from sentence_transformers import SentenceTransformer

DB_PATH = "data/chunks.db"
INDEX_PATH = "data/index.faiss"
IDS_PATH = "data/ids.npy"

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index(INDEX_PATH)
ids = np.load(IDS_PATH)

def token_overlap(query, text):
    q = set(re.findall(r'\w+', query.lower()))
    t = set(re.findall(r'\w+', text.lower()))
    return len(q & t) / max(1, len(q))

def baseline_search(query, k=5):
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, k)
    results = []
    for s, idx in zip(scores[0], idxs[0]):
        rid = int(ids[idx])
        row = cur.execute("SELECT doc_title, doc_url, page, chunk_text FROM chunks WHERE id=?",(rid,)).fetchone()
        results.append({"id":rid,"title":row[0],"url":row[1],"page":row[2],"text":row[3],"score":float((s+1)/2)})
    return results

def hybrid_search(query, k=5):
    base = baseline_search(query, k*3)
    for r in base:
        kw = token_overlap(query, r["text"])
        final = 0.6*r["score"] + 0.35*kw
        r["final_score"]=final
    base.sort(key=lambda x: x["final_score"], reverse=True)
    return base[:k]
