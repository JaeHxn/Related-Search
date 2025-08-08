# 연관 검색어 자동 추천 시스템

이 프로젝트는 하이브리드 방식의 연관 검색어 자동 추천 시스템을 구현한 것입니다.

## 주요 기능

1. **자동 완성 기능**
   - 사용자가 입력하는 도중에 빈도수 기반으로 추천
   - 실시간 접두어 매칭을 통한 빠른 응답

2. **연관 검색어 추천**
   - 그래프 기반 추천
   - Word2Vec 기반 추천
   - FastText 기반 추천
   - 위 세 가지 방식을 결합한 하이브리드 추천

3. **캐싱 시스템**
   - 일별 캐시 관리
   - Milvus 데이터베이스 연동
   - 빠른 응답을 위한 그래프 구조 저장

## 시스템 구조

### 1. `main.py`
- 핵심 로직 구현
- 데이터 처리 및 그래프 구축
- 캐시 관리
- 추천 알고리즘 구현

### 2. `server.py`
- FastAPI 기반 웹 서버
- RESTful API 엔드포인트 제공
- 정적 파일 서빙

### 3. `ai_models.py`
- AI 모델 통합 관리
- Word2Vec, FastText, BERT 모델 구현
- 하이브리드 추천 로직

### 4. `static/index.html`
- 웹 인터페이스
- 실시간 검색어 추천 UI

## 설치 및 실행

1. 필요한 패키지 설치:
```bash
pip install fastapi uvicorn networkx pandas pymilvus gensim transformers torch
```

2. 서버 실행:
```bash
python server.py
```


## API 엔드포인트

- `/suggest/`: 검색어 추천 API
- `/edges/{token}`: 토큰의 엣지 정보 조회 API

## 캐시 파일 설명

- `product_names_[날짜].json`: 제품명 캐시
- `token_freq_[날짜].json`: 토큰 빈도수
- `token_edges_[날짜].json`: 그래프 엣지 정보
