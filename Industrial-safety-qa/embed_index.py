import sqlite3, numpy as np, faiss
from sentence_transformers import SentenceTransformer

DB_PATH = "data/chunks.db"
INDEX_PATH = "data/index.faiss"
IDS_PATH = "data/ids.npy"

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
rows = cur.execute("SELECT id, chunk_text FROM chunks").fetchall()
ids, texts = zip(*rows)

model = SentenceTransformer("all-MiniLM-L6-v2")
embs = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=True)

faiss.normalize_L2(embs)
index = faiss.IndexFlatIP(embs.shape[1])
index.add(embs)

faiss.write_index(index, INDEX_PATH)
np.save(IDS_PATH, np.array(ids))
conn.close()
print(f"FAISS index saved: {INDEX_PATH}")
