This project builds a small question-answering service over a **tiny set of industrial safety PDFs**.  
It provides:
- **Baseline similarity search** (FAISS + embeddings)
- **Hybrid reranker** (FAISS + keyword BM25-like)
- A single API endpoint to ask questions, get extractive answers with citations, or abstain if confidence is low.

