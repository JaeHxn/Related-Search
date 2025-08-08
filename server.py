from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from typing import List
import uvicorn
from main import load_or_refresh_cache, build_vocab_and_graph, smart_suggest, show_edges_for_token

app = FastAPI(title="검색어 추천 API")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 변수로 데이터 유지
TITLES = []
COUNTER = None
GRAPH = None
VOCAB = []

@app.on_event("startup")
async def startup_event():
    """서버 시작시 데이터 로드"""
    global TITLES, COUNTER, GRAPH, VOCAB
    print("🔄 데이터 로딩 중...")
    TITLES = load_or_refresh_cache()
    COUNTER, GRAPH = build_vocab_and_graph(TITLES)
    VOCAB = list(COUNTER.keys())
    print(f"✅ 데이터 로드 완료! 총 단어 수: {len(VOCAB)}")

@app.get("/suggest/", response_model=List[str])
async def get_suggestions(
    query: str = Query(..., description="검색어 (예: '문구' 또는 '접이')")
):
    """검색어 자동완성 및 연관검색어 추천 API"""
    return smart_suggest(query, VOCAB, COUNTER, GRAPH)

@app.get("/edges/{token}")
async def get_token_edges(
    token: str,
    top_n: int = Query(default=10, description="반환할 최대 엣지 수")
):
    """특정 단어의 엣지 정보를 반환하는 API"""
    if token not in GRAPH:
        return {"error": f"'{token}' 는 그래프에 존재하지 않습니다."}
    
    neighbors = GRAPH[token]
    sorted_neighbors = sorted(
        neighbors.items(), 
        key=lambda x: x[1]["weight"],
        reverse=True
    )[:top_n]
    
    return {
        "token": token,
        "total_edges": len(neighbors),
        "edges": [
            {"word": word, "weight": data["weight"]} 
            for word, data in sorted_neighbors
        ]
    }

# 마지막에 정적 파일 서빙 설정
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )