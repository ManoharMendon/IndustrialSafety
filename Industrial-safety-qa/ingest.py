import os, json, sqlite3, re
import pdfplumber
from pathlib import Path
import nltk
nltk.download('punkt')

DB_PATH = "data/chunks.db"
PDF_DIR = "data/pdfs"
SOURCES_JSON = "sources.json"

os.makedirs("data", exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

# Load sources.json
with open(SOURCES_JSON) as f:
    sources = json.load(f)

# Create SQLite tables
conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
cur.execute("""
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  doc_id TEXT,
  doc_title TEXT,
  doc_url TEXT,
  chunk_text TEXT,
  page INTEGER
)
""")
cur.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_text, content='chunks', content_rowid='id')")

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_text(text, max_words=250, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        if end == len(words): break
        start = end - overlap
    return chunks

# Process PDFs
for src in sources:
    pdf_path = os.path.join(PDF_DIR, os.path.basename(src["file"]))
    if not os.path.exists(pdf_path):
        continue
    print(f"Processing {pdf_path}")
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if not text: continue
            chunks = chunk_text(text)
            for ch in chunks:
                cur.execute("INSERT INTO chunks (doc_id, doc_title, doc_url, chunk_text, page) VALUES (?,?,?,?,?)",
                            (src["id"], src["title"], src["url"], ch, pno))
                rowid = cur.lastrowid
                cur.execute("INSERT INTO chunks_fts(rowid, chunk_text) VALUES (?,?)", (rowid, ch))

conn.commit()
conn.close()
print("Ingestion done. Database ready at data/chunks.db")
