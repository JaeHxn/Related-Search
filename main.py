import os
import json
import re
from datetime import datetime, timedelta
from collections import Counter
import networkx as nx
import pandas as pd
from pymilvus import connections, Collection
import bisect
from typing import Tuple, Dict, List, Optional
import pickle
from ai_models import SearchAIModel

import numpy as np
from gensim.models import Word2Vec, FastText
from transformers import BertTokenizer, BertModel
import torch

# ──────────────────────────────
# 설정
TODAY = datetime.now().strftime('%Y%m%d')
CACHE_JSON = f"product_names_{TODAY}.json"
VOCAB_JSON = f"token_freq_{TODAY}.json"
VOCAB_XLSX = f"token_freq_{TODAY}.xlsx"

# EDGE_JSON = f"token_edges_{TODAY}.json"
# EDGE_XLSX_PREFIX = f"token_edges_{TODAY}_part"

GRAPH_PKL  = f"token_graph_L1_{TODAY}.gpickle" # 오늘자 L1 그래프 (gpickle)
NEIGHBORS_JSON = f"token_neighbors_top50_L1_{TODAY}.json"  # 토큰별 Top-N 이웃
TOPN_DEFAULT = 50

# AI 모델 캐시 (오늘자)
W2V_PATH = f"w2v_{TODAY}.bin"
FT_PATH  = f"fasttext_{TODAY}.bin"
# KoBERT는 허깅페이스 캐시 사용. 필요 시 플래그로 on/off
USE_BERT = False                      # 필요시 True로

MILVUS_HOST = "114.110.135.96"
MILVUS_PORT = "19530"
COLLECTION_NAME = "ownerclan_weekly_0428"
FETCH_LIMIT = 16384
CACHE_TTL = timedelta(days=1)

# ──────────────────────────────
# def fetch_all_titles(limit=FETCH_LIMIT):
#     connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
#     col = Collection(COLLECTION_NAME)
#     titles = []
#     last_code = ""
#     while True:
#         hits = col.query(
#             expr=f"product_code > '{last_code}'",
#             output_fields=["market_product_name", "product_code"],
#             limit=limit
#         )
#         if not hits:
#             break
#         for doc in hits:
#             name = doc.get("market_product_name")
#             if name:
#                 titles.append(name)
#         last_code = hits[-1]["product_code"]
#     return titles

# def load_or_refresh_cache():
#     if os.path.exists(CACHE_JSON):
#         print(f"✅ 오늘자 캐시 발견: {CACHE_JSON}")
#         with open(CACHE_JSON, "r", encoding="utf-8") as f:
#             return json.load(f)
#     print("🔄 오늘자 캐시 없음 → Milvus에서 로드 중...")
#     titles = fetch_all_titles()
#     with open(CACHE_JSON, "w", encoding="utf-8") as f:
#         json.dump(titles, f, ensure_ascii=False)
#     print(f"✅ 캐시 저장 완료: {CACHE_JSON}")
#     return titles

# def clean_and_split(s: str):
#     parts = re.split(r"[\s\(\)\-\+\d/]+", s)
#     return [p for p in parts if len(p) > 1]

# def build_vocab_and_graph(titles):
#     counter = Counter()
#     G = nx.Graph()
#     for name in titles:
#         toks = clean_and_split(name)
#         counter.update(toks)
#         for i in range(len(toks)):
#             for j in range(i+1, len(toks)):
#                 u, v = toks[i], toks[j]
#                 weight = G[u][v]["weight"] + 1 if G.has_edge(u, v) else 1
#                 G.add_edge(u, v, weight=weight)
#     return counter, G

# def save_token_frequency(counter):
#     with open(VOCAB_JSON, "w", encoding="utf-8") as f:
#         json.dump(counter.most_common(), f, ensure_ascii=False)
#     df = pd.DataFrame(counter.most_common(), columns=["단어", "빈도수"])
#     df.to_excel(VOCAB_XLSX, index=False)
#     print(f"✅ 단어 빈도 저장 완료: {VOCAB_JSON}, {VOCAB_XLSX}")

# def save_graph_edges_split(G, max_rows_per_file=1_000_000):
#     edge_list = [{"source": u, "target": v, "weight": d["weight"]}
#                  for u, v, d in G.edges(data=True)]

#     with open(EDGE_JSON, "w", encoding="utf-8") as f:
#         json.dump(edge_list, f, ensure_ascii=False)
#     print(f"✅ 전체 엣지 JSON 저장 완료: {EDGE_JSON}")

#     total = len(edge_list)
#     for i in range(0, total, max_rows_per_file):
#         chunk = edge_list[i:i+max_rows_per_file]
#         df = pd.DataFrame(chunk)
#         file_name = f"{EDGE_XLSX_PREFIX}{i//max_rows_per_file + 1}.xlsx"
#         df.to_excel(file_name, index=False)
#         print(f"✅ 엣지 엑셀 분할 저장: {file_name} ({len(chunk)} rows)")

# def autocomplete_by_freq(prefix, vocab, freq_counter, limit=10):
#     """
#     ⛳ 단어 입력 중일 때: prefix로 시작하는 단어들을 빈도순으로 정렬하여 반환
#     """
#     matches = [tok for tok in vocab if tok.startswith(prefix)]
#     sorted_matches = sorted(matches, key=lambda x: freq_counter[x], reverse=True)
#     return sorted_matches[:limit]

# def edge_suggestions(token, G, limit=10):
#     """
#     ⛳ 단어가 완성되었을 때: 엣지 그래프에서 연결된 단어를 weight 기준으로 정렬하여 반환
#     """
#     if token not in G:
#         return []
#     neighbors = G[token].items()
#     sorted_neighbors = sorted(neighbors, key=lambda x: x[1]["weight"], reverse=True)
#     return [f"{token} {n[0]}" for n in sorted_neighbors[:limit]]

# def is_token_completed(text, vocab):
#     """
#     🔍 입력 문자열이 vocab에 있는지 판단
#     """
#     return text in vocab


# # AI 모델 인스턴스 생성
# ai_model = SearchAIModel()

# def smart_suggest(input_text, vocab, freq_counter, G, limit=10, use_ai=True):
#     """
#     🧠 메인 함수: 입력값에 따라 빈도 기반 또는 엣지 기반 추천
#     AI 모델을 사용하여 추천 결과를 개선
#     """
#     input_text = input_text.strip()

#     if not input_text:
#         return []

#     if is_token_completed(input_text, freq_counter):
#         # 완성된 단어 → 엣지 기반 연관어 추천
#         graph_suggestions = edge_suggestions(input_text, G, limit)
        
#         if use_ai and ai_model.word2vec_model:
#             # AI 모델과 그래프 기반 추천을 결합
#             return ai_model.get_hybrid_suggestions(
#                 input_text, 
#                 graph_suggestions,
#                 weight_w2v=0.3,
#                 weight_fasttext=0.3,
#                 weight_graph=0.4,
#                 topn=limit
#             )
#         return graph_suggestions
#     else:
#         # 입력 중인 접두사 → 단어 빈도 기반 자동완성
#         return autocomplete_by_freq(input_text, vocab, freq_counter, limit)

# def show_edges_for_token(token: str, G: nx.Graph, top_n: int = 10):
#     if token not in G:
#         print(f"❌ '{token}' 는 그래프에 존재하지 않습니다.")
#         return

#     neighbors = G[token]  # token과 연결된 이웃 노드
#     total_edges = len(neighbors)

#     # weight 기준 정렬
#     sorted_neighbors = sorted(
#         neighbors.items(), key=lambda x: x[1]["weight"], reverse=True
#     )[:top_n]

#     print(f"📌 '{token}' 와 연결된 엣지 수: {total_edges}")
#     print(f"🔗 상위 {top_n} 단어:")
#     for i, (word, data) in enumerate(sorted_neighbors, 1):
#         print(f"{i:>2}. {word:<20} | weight = {data['weight']}")

# # ──────────────────────────────
# if __name__ == "__main__":
#     titles = load_or_refresh_cache()
#     counter, G = build_vocab_and_graph(titles)
#     vocab = list(counter.keys())
#     print(f"📊 총 단어 수: {len(vocab)}")
#     print(smart_suggest("문", vocab, counter, G))
#     print(smart_suggest("문구", vocab, counter, G))
#     print(smart_suggest("접이", vocab, counter, G))
#     print(smart_suggest("접이식카트", vocab, counter, G))
#     # save_token_frequency(counter)
#     # save_graph_edges_split(G)


# ──────────────────────────────
# 1) 데이터 소스: Milvus에서 제목 끌어오기 (+ 오늘자 캐시)
def fetch_all_titles(limit: int = FETCH_LIMIT) -> List[str]:
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    col = Collection(COLLECTION_NAME)
    titles: List[str] = []
    last_code = ""
    while True:
        hits = col.query(
            expr=f"product_code > '{last_code}'",
            output_fields=["market_product_name", "product_code"],
            limit=limit,
        )
        if not hits:
            break
        for doc in hits:
            name = doc.get("market_product_name")
            if name:
                titles.append(name)
        last_code = hits[-1]["product_code"]
    return titles

def load_or_refresh_cache() -> List[str]:
    if os.path.exists(CACHE_JSON):
        print(f"✅ 오늘자 캐시 발견: {CACHE_JSON}")
        with open(CACHE_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    print("🔄 오늘자 캐시 없음 → Milvus에서 로드 중...")
    titles = fetch_all_titles()
    with open(CACHE_JSON, "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False)
    print(f"✅ 캐시 저장 완료: {CACHE_JSON}")
    return titles

# ──────────────────────────────
# 2) 전처리 & L1 그래프 빌드
_SPLIT_RE = re.compile(r"[\s\(\)\-\+\d/]+")  # 토큰 분리 정규식(사전컴파일)

def clean_and_split(s: str) -> List[str]:
    parts = _SPLIT_RE.split(s)
    return [p for p in parts if len(p) > 1]

def build_vocab_and_graph(titles: List[str]) -> Tuple[Counter, nx.Graph]:
    counter: Counter = Counter()
    G = nx.Graph()
    for name in titles:
        toks = clean_and_split(name)
        if not toks:
            continue
        counter.update(toks)
        # L1: 같은 문장(상품명) 내 토큰 쌍 co-occurrence (O(k^2))
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                u, v = toks[i], toks[j]
                w = G[u][v]["weight"] + 1 if G.has_edge(u, v) else 1
                G.add_edge(u, v, weight=w)
    return counter, G

# ──────────────────────────────
# 캐시 I/O (빈도/그래프/TopN)
def save_vocab(counter: Counter) -> None:
    with open(VOCAB_JSON, "w", encoding="utf-8") as f:
        json.dump(counter.most_common(), f, ensure_ascii=False)
    df = pd.DataFrame(counter.most_common(), columns=["단어", "빈도수"])
    df.to_excel(VOCAB_XLSX, index=False)
    print(f"✅ 단어 빈도 저장 완료: {VOCAB_JSON}, {VOCAB_XLSX}")

def save_graph(G):
    with open(GRAPH_PKL, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ 그래프 저장 완료: {GRAPH_PKL}")

def load_vocab_from_cache() -> Optional[Counter]:
    if not os.path.exists(VOCAB_JSON):
        return None
    with open(VOCAB_JSON, "r", encoding="utf-8") as f:
        most_common = json.load(f)
    return Counter(dict(most_common))

def load_graph_from_cache():
    if not os.path.exists(GRAPH_PKL):
        return None
    with open(GRAPH_PKL, "rb") as f:
        G = pickle.load(f)
    print(f"✅ 그래프 로드 완료: {GRAPH_PKL}")
    return G

def save_neighbors_topn(G: nx.Graph, topn: int = TOPN_DEFAULT) -> None:
    neigh: Dict[str, List[Dict]] = {}
    for t in G.nodes:
        nb = sorted(G[t].items(), key=lambda x: x[1]["weight"], reverse=True)[:topn]
        neigh[t] = [{"word": w, "weight": d["weight"]} for w, d in nb]
    with open(NEIGHBORS_JSON, "w", encoding="utf-8") as f:
        json.dump(neigh, f, ensure_ascii=False)
    print(f"✅ 토큰별 Top{topn} 이웃 저장 완료: {NEIGHBORS_JSON}")

def load_neighbors_topn() -> Optional[Dict[str, List[Dict]]]:
    if not os.path.exists(NEIGHBORS_JSON):
        return None
    with open(NEIGHBORS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)

# ──────────────────────────────
# AI 모델: 학습/로드/제안 (Word2Vec, FastText, BERT 옵션)
class SearchAIModel:
    def __init__(self):
        self.word2vec_model: Optional[Word2Vec] = None
        self.fasttext_model: Optional[FastText] = None
        self.bert_tokenizer = None
        self.bert_model = None

    def train_word2vec(self, titles: List[str], vector_size: int = 100):
        sentences = [clean_and_split(t) for t in titles]
        self.word2vec_model = Word2Vec(
            sentences,
            vector_size=vector_size,
            window=5,
            min_count=1,
            workers=4,
        )
        print("✅ Word2Vec 학습 완료")

    def train_fasttext(self, titles: List[str], vector_size: int = 100):
        sentences = [clean_and_split(t) for t in titles]
        self.fasttext_model = FastText(
            sentences,
            vector_size=vector_size,
            window=5,
            min_count=1,
            workers=4,
        )
        print("✅ FastText 학습 완료")

    def load_bert(self):
        self.bert_tokenizer = BertTokenizer.from_pretrained("skt/kobert-base-v1")
        self.bert_model = BertModel.from_pretrained("skt/kobert-base-v1")
        print("✅ KoBERT 로드 완료")

    def get_word2vec_suggestions(self, query: str, topn: int = 10) -> List[Tuple[str, float]]:
        if not self.word2vec_model or query not in self.word2vec_model.wv:
            return []
        return self.word2vec_model.wv.most_similar(query, topn=topn)

    def get_fasttext_suggestions(self, query: str, topn: int = 10) -> List[Tuple[str, float]]:
        if not self.fasttext_model:
            return []
        return self.fasttext_model.wv.most_similar(query, topn=topn)

    def get_bert_embedding(self, text: str) -> Optional[np.ndarray]:
        if not self.bert_model or not self.bert_tokenizer:
            return None
        inputs = self.bert_tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings.numpy()

    def get_hybrid_suggestions(
        self,
        query: str,
        graph_suggestions: List[str],
        weight_w2v: float = 0.3,
        weight_fasttext: float = 0.3,
        weight_graph: float = 0.4,
        topn: int = 10,
    ) -> List[str]:
        results: Dict[str, float] = {}
        # 그래프 기반
        for i, sugg in enumerate(graph_suggestions):
            score = 1 - (i / max(1, len(graph_suggestions)))
            results[sugg] = results.get(sugg, 0.0) + weight_graph * score
        # W2V
        if self.word2vec_model and query in self.word2vec_model.wv:
            for w, s in self.get_word2vec_suggestions(query, topn=topn):
                results[w] = results.get(w, 0.0) + weight_w2v * float(s)
        # FT
        if self.fasttext_model:
            for w, s in self.get_fasttext_suggestions(query, topn=topn):
                results[w] = results.get(w, 0.0) + weight_fasttext * float(s)
        # 정렬
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        return [w for w, _ in sorted_results[:topn]]

# 전역 AI 인스턴스
ai_model = SearchAIModel()

def _save_gensim_model(model, path: str):
    model.save(path)
    print(f"✅ 모델 저장: {path}")

def _load_gensim_model(cls, path: str):
    m = cls.load(path)
    print(f"✅ 모델 로드: {path}")
    return m

def load_or_build_ai_models(titles: List[str]) -> None:
    """오늘자 Word2Vec / FastText 모델 캐시를 우선 로드, 없으면 학습 후 저장"""
    # Word2Vec
    if os.path.exists(W2V_PATH):
        ai_model.word2vec_model = _load_gensim_model(Word2Vec, W2V_PATH)
    else:
        ai_model.train_word2vec(titles, vector_size=100)
        _save_gensim_model(ai_model.word2vec_model, W2V_PATH)

    # FastText
    if os.path.exists(FT_PATH):
        ai_model.fasttext_model = _load_gensim_model(FastText, FT_PATH)
    else:
        ai_model.train_fasttext(titles, vector_size=100)
        _save_gensim_model(ai_model.fasttext_model, FT_PATH)

    # KoBERT (옵션)
    if USE_BERT:
        ai_model.load_bert()

# ──────────────────────────────
# 캐시 우선 로드 / 없으면 빌드 + AI 모델 로딩까지
def load_or_build_all(topn: int = TOPN_DEFAULT):
    counter = load_vocab_from_cache()
    G = load_graph_from_cache()
    neighbors = load_neighbors_topn()

    if counter is not None and G is not None and neighbors is not None:
        print("✅ 오늘자 캐시(빈도/그래프/이웃) 즉시 로드")
        # AI 모델은 제목 캐시를 이용해 로드/학습 (제목 캐시는 반드시 존재)
        titles = load_or_refresh_cache()
        load_or_build_ai_models(titles)
        vocab = list(counter.keys())
        return titles, counter, G, neighbors, vocab

    print("🔄 오늘자 캐시 불완전 → 새로 빌드")
    titles = load_or_refresh_cache()
    counter, G = build_vocab_and_graph(titles)
    save_vocab(counter)
    save_graph(G)
    save_neighbors_topn(G, topn=topn)
    neighbors = load_neighbors_topn() or {}

    # AI 모델 로드/학습
    load_or_build_ai_models(titles)

    vocab = list(counter.keys())
    return titles, counter, G, neighbors, vocab

# ──────────────────────────────
# 자동완성/연관어 추천 (그래프 + AI 하이브리드)
def autocomplete_by_freq(prefix: str, vocab: List[str], freq_counter: Counter, limit: int = 10) -> List[str]:
    matches = [tok for tok in vocab if tok.startswith(prefix)]
    sorted_matches = sorted(matches, key=lambda x: freq_counter[x], reverse=True)
    return sorted_matches[:limit]

def is_token_completed(text: str, vocab: List[str]) -> bool:
    return text in vocab

def edge_suggestions(token: str, neighbors_map: Dict[str, List[Dict]], limit: int = 10) -> List[str]:
    lst = neighbors_map.get(token, [])
    return [f"{token} {item['word']}" for item in lst[:limit]]

def smart_suggest(input_text: str, vocab: List[str], freq_counter: Counter, neighbors_map: Dict[str, List[Dict]], limit: int = 10, use_ai: bool = True) -> List[str]:
    q = (input_text or "").strip()
    if not q:
        return []

    if is_token_completed(q, vocab):
        graph_sugs = edge_suggestions(q, neighbors_map, limit=limit)
        if use_ai and (ai_model.word2vec_model or ai_model.fasttext_model):
            return ai_model.get_hybrid_suggestions(
                q, graph_sugs, weight_w2v=0.3, weight_fasttext=0.3, weight_graph=0.4, topn=limit
            )
        return graph_sugs
    else:
        return autocomplete_by_freq(q, vocab, freq_counter, limit=limit)


if __name__ == "__main__":
    # 로컬 테스트
    titles, counter, G, neighbors, vocab = load_or_build_all(topn=TOPN_DEFAULT)
    print(f"📊 단어 수={len(vocab)}, 노드={G.number_of_nodes()}, 엣지={G.number_of_edges()}")
    print(smart_suggest("문", vocab, counter, neighbors, limit=10))
    print(smart_suggest("문구", vocab, counter, neighbors, limit=10))
    print(smart_suggest("접이", vocab, counter, neighbors, limit=10))
    print(smart_suggest("접이식카트", vocab, counter, neighbors, limit=10))


