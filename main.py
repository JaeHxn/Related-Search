import os
import json
import re
from datetime import datetime, timedelta
from collections import Counter
import networkx as nx
import pandas as pd
from pymilvus import connections, Collection
import bisect

# ──────────────────────────────
# 설정
TODAY = datetime.now().strftime('%Y%m%d')
CACHE_JSON = f"product_names_{TODAY}.json"
VOCAB_JSON = f"token_freq_{TODAY}.json"
VOCAB_XLSX = f"token_freq_{TODAY}.xlsx"
EDGE_JSON = f"token_edges_{TODAY}.json"
EDGE_XLSX_PREFIX = f"token_edges_{TODAY}_part"

MILVUS_HOST = "114.110.135.96"
MILVUS_PORT = "19530"
COLLECTION_NAME = "ownerclan_weekly_0428"
FETCH_LIMIT = 16384
CACHE_TTL = timedelta(days=1)

# ──────────────────────────────
def fetch_all_titles(limit=FETCH_LIMIT):
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
    col = Collection(COLLECTION_NAME)
    titles = []
    last_code = ""
    while True:
        hits = col.query(
            expr=f"product_code > '{last_code}'",
            output_fields=["market_product_name", "product_code"],
            limit=limit
        )
        if not hits:
            break
        for doc in hits:
            name = doc.get("market_product_name")
            if name:
                titles.append(name)
        last_code = hits[-1]["product_code"]
    return titles

def load_or_refresh_cache():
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

def clean_and_split(s: str):
    parts = re.split(r"[\s\(\)\-\+\d/]+", s)
    return [p for p in parts if len(p) > 1]

def build_vocab_and_graph(titles):
    counter = Counter()
    G = nx.Graph()
    for name in titles:
        toks = clean_and_split(name)
        counter.update(toks)
        for i in range(len(toks)):
            for j in range(i+1, len(toks)):
                u, v = toks[i], toks[j]
                weight = G[u][v]["weight"] + 1 if G.has_edge(u, v) else 1
                G.add_edge(u, v, weight=weight)
    return counter, G

def save_token_frequency(counter):
    with open(VOCAB_JSON, "w", encoding="utf-8") as f:
        json.dump(counter.most_common(), f, ensure_ascii=False)
    df = pd.DataFrame(counter.most_common(), columns=["단어", "빈도수"])
    df.to_excel(VOCAB_XLSX, index=False)
    print(f"✅ 단어 빈도 저장 완료: {VOCAB_JSON}, {VOCAB_XLSX}")

def save_graph_edges_split(G, max_rows_per_file=1_000_000):
    edge_list = [{"source": u, "target": v, "weight": d["weight"]}
                 for u, v, d in G.edges(data=True)]

    with open(EDGE_JSON, "w", encoding="utf-8") as f:
        json.dump(edge_list, f, ensure_ascii=False)
    print(f"✅ 전체 엣지 JSON 저장 완료: {EDGE_JSON}")

    total = len(edge_list)
    for i in range(0, total, max_rows_per_file):
        chunk = edge_list[i:i+max_rows_per_file]
        df = pd.DataFrame(chunk)
        file_name = f"{EDGE_XLSX_PREFIX}{i//max_rows_per_file + 1}.xlsx"
        df.to_excel(file_name, index=False)
        print(f"✅ 엣지 엑셀 분할 저장: {file_name} ({len(chunk)} rows)")

def autocomplete_by_freq(prefix, vocab, freq_counter, limit=10):
    """
    ⛳ 단어 입력 중일 때: prefix로 시작하는 단어들을 빈도순으로 정렬하여 반환
    """
    matches = [tok for tok in vocab if tok.startswith(prefix)]
    sorted_matches = sorted(matches, key=lambda x: freq_counter[x], reverse=True)
    return sorted_matches[:limit]

def edge_suggestions(token, G, limit=10):
    """
    ⛳ 단어가 완성되었을 때: 엣지 그래프에서 연결된 단어를 weight 기준으로 정렬하여 반환
    """
    if token not in G:
        return []
    neighbors = G[token].items()
    sorted_neighbors = sorted(neighbors, key=lambda x: x[1]["weight"], reverse=True)
    return [f"{token} {n[0]}" for n in sorted_neighbors[:limit]]

def is_token_completed(text, vocab):
    """
    🔍 입력 문자열이 vocab에 있는지 판단
    """
    return text in vocab

def smart_suggest(input_text, vocab, freq_counter, G, limit=10):
    """
    🧠 메인 함수: 입력값에 따라 빈도 기반 또는 엣지 기반 추천
    """
    input_text = input_text.strip()

    if not input_text:
        return []

    if is_token_completed(input_text, freq_counter):
        # 완성된 단어 → 엣지 기반 연관어 추천
        return edge_suggestions(input_text, G, limit)
    else:
        # 입력 중인 접두사 → 단어 빈도 기반 자동완성
        return autocomplete_by_freq(input_text, vocab, freq_counter, limit)

def show_edges_for_token(token: str, G: nx.Graph, top_n: int = 10):
    if token not in G:
        print(f"❌ '{token}' 는 그래프에 존재하지 않습니다.")
        return

    neighbors = G[token]  # token과 연결된 이웃 노드
    total_edges = len(neighbors)

    # weight 기준 정렬
    sorted_neighbors = sorted(
        neighbors.items(), key=lambda x: x[1]["weight"], reverse=True
    )[:top_n]

    print(f"📌 '{token}' 와 연결된 엣지 수: {total_edges}")
    print(f"🔗 상위 {top_n} 단어:")
    for i, (word, data) in enumerate(sorted_neighbors, 1):
        print(f"{i:>2}. {word:<20} | weight = {data['weight']}")

# ──────────────────────────────
if __name__ == "__main__":
    titles = load_or_refresh_cache()
    counter, G = build_vocab_and_graph(titles)
    vocab = list(counter.keys())
    print(f"📊 총 단어 수: {len(vocab)}")
    print(smart_suggest("문", vocab, counter, G))
    print(smart_suggest("문구", vocab, counter, G))
    print(smart_suggest("접이", vocab, counter, G))
    print(smart_suggest("접이식카트", vocab, counter, G))
    # save_token_frequency(counter)
    # save_graph_edges_split(G)
