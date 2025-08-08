from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from typing import List, Dict
from contextlib import asynccontextmanager
import uvicorn

from main import load_or_build_all, smart_suggest, is_token_completed, autocomplete_by_freq


# 전역
TITLES = []
COUNTER = None
GRAPH = None
VOCAB: List[str] = []
NEIGH: Dict[str, List[Dict]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global TITLES, COUNTER, GRAPH, VOCAB, NEIGH
    print("🔄 (lifespan) 로딩 시작…")
    TITLES, COUNTER, GRAPH, NEIGH, VOCAB = load_or_build_all(topn=50)
    print(f"✅ (lifespan) 로딩 완료! vocab={len(VOCAB)}, nodes={GRAPH.number_of_nodes()}, edges={GRAPH.number_of_edges()}")
    yield
    print("🛑 (lifespan) 종료")

app = FastAPI(title="검색어 추천 API (Graph + AI Cache)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 필요시 제한
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    if COUNTER is None or GRAPH is None or not VOCAB:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {
        "ok": True,
        "vocab_size": len(VOCAB),
        "nodes": GRAPH.number_of_nodes(),
        "edges": GRAPH.number_of_edges(),
    }

@app.get("/suggest/", response_model=List[str])
async def get_suggestions(
    query: str = Query(..., description="검색어 (예: '문구' 또는 '접이')"),
    limit: int = Query(10, ge=1, le=50),
    use_ai: bool = Query(True),
):
    if COUNTER is None or GRAPH is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return smart_suggest(query, VOCAB, COUNTER, NEIGH, limit=limit, use_ai=use_ai)

@app.get("/edges/{token}")
async def get_token_edges(
    token: str,
    top_n: int = Query(10, ge=1, le=100),
):
    if GRAPH is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    lst = NEIGH.get(token, [])
    return {"token": token, "total_edges": len(lst), "edges": lst[:top_n]}

# 정적 파일
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)