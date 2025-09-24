# utils.py
import re
import sqlite3

DB_PATH = "data/chunks.db"

# ---------------------
# Text Cleaning
# ---------------------
def clean_text(text: str) -> str:
    """Clean text by removing extra whitespace and weird characters."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text

# ---------------------
# Tokenization
# ---------------------
def simple_tokenize(text: str):
    """Lowercase split on alphanumerics only."""
    return re.findall(r"\w+", text.lower())

# ---------------------
# Token Overlap
# ---------------------
def token_overlap(query: str, text: str) -> float:
    """Compute token overlap ratio between query and text."""
    qtokens = set(simple_tokenize(query))
    ttokens = set(simple_tokenize(text))
    if not qtokens:
        return 0.0
    return len(qtokens & ttokens) / len(qtokens)

# ---------------------
# SQLite helpers
# ---------------------
def get_db():
    """Return a SQLite connection (read-only)."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def fetch_chunk_by_id(chunk_id: int):
    """Fetch chunk row by ID from DB."""
    conn = get_db()
    row = conn.execute("SELECT * FROM chunks WHERE id=?", (chunk_id,)).fetchone()
    conn.close()
    if row:
        return dict(row)
    return None
