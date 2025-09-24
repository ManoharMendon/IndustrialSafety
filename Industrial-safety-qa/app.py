from fastapi import FastAPI
from pydantic import BaseModel
from search import baseline_search, hybrid_search

app = FastAPI()

class Query(BaseModel):
    q: str
    k: int = 5
    mode: str = "hybrid"

@app.post("/ask")
def ask(query: Query):
    if query.mode=="baseline":
        results = baseline_search(query.q, query.k)
    else:
        results = hybrid_search(query.q, query.k)

    if not results or results[0].get("final_score", results[0]["score"]) < 0.25:
        return {"answer": None, "contexts": results, "reranker_used": query.mode, "meta":{"abstained":True}}
    
    ans = results[0]["text"]
    return {"answer": ans, "contexts": results, "reranker_used": query.mode, "meta":{"abstained":False}}
