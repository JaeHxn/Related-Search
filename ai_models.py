import numpy as np
from gensim.models import Word2Vec, FastText
from transformers import BertTokenizer, BertModel
import torch
from typing import List, Tuple

class SearchAIModel:
    def __init__(self):
        self.word2vec_model = None
        self.fasttext_model = None
        self.bert_tokenizer = None
        self.bert_model = None
        self.word_vectors = {}
        
    def train_word2vec(self, titles: List[str], vector_size: int = 100):
        """Word2Vec 모델 학습"""
        sentences = [title.split() for title in titles]
        self.word2vec_model = Word2Vec(sentences, 
                                     vector_size=vector_size, 
                                     window=5, 
                                     min_count=1,
                                     workers=4)
        print("✅ Word2Vec 모델 학습 완료")
        
    def train_fasttext(self, titles: List[str], vector_size: int = 100):
        """FastText 모델 학습"""
        sentences = [title.split() for title in titles]
        self.fasttext_model = FastText(sentences,
                                     vector_size=vector_size,
                                     window=5,
                                     min_count=1,
                                     workers=4)
        print("✅ FastText 모델 학습 완료")
        
    def load_bert(self):
        """KoBERT 모델 로드"""
        self.bert_tokenizer = BertTokenizer.from_pretrained('skt/kobert-base-v1')
        self.bert_model = BertModel.from_pretrained('skt/kobert-base-v1')
        print("✅ BERT 모델 로드 완료")
        
    def get_word2vec_suggestions(self, query: str, topn: int = 10) -> List[Tuple[str, float]]:
        """Word2Vec 기반 유사 검색어 추천"""
        if not self.word2vec_model or query not in self.word2vec_model.wv:
            return []
        
        similar_words = self.word2vec_model.wv.most_similar(query, topn=topn)
        return similar_words
    
    def get_fasttext_suggestions(self, query: str, topn: int = 10) -> List[Tuple[str, float]]:
        """FastText 기반 유사 검색어 추천"""
        if not self.fasttext_model:
            return []
        
        similar_words = self.fasttext_model.wv.most_similar(query, topn=topn)
        return similar_words
    
    def get_bert_embedding(self, text: str) -> np.ndarray:
        """BERT를 사용한 텍스트 임베딩 추출"""
        if not self.bert_model or not self.bert_tokenizer:
            return None
        
        inputs = self.bert_tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
        
        return embeddings.numpy()
    
    def get_hybrid_suggestions(self, query: str, graph_suggestions: List[str], 
                             weight_w2v: float = 0.3,
                             weight_fasttext: float = 0.3,
                             weight_graph: float = 0.4,
                             topn: int = 10) -> List[str]:
        """그래프 기반, Word2Vec, FastText 결과를 결합한 하이브리드 추천"""
        results = {}
        
        # 그래프 기반 점수
        for i, sugg in enumerate(graph_suggestions):
            score = 1 - (i / len(graph_suggestions))
            results[sugg] = weight_graph * score
            
        # Word2Vec 점수
        if self.word2vec_model and query in self.word2vec_model.wv:
            w2v_suggestions = self.get_word2vec_suggestions(query, topn=topn)
            for word, score in w2v_suggestions:
                if word in results:
                    results[word] += weight_w2v * score
                else:
                    results[word] = weight_w2v * score
                    
        # FastText 점수
        if self.fasttext_model:
            ft_suggestions = self.get_fasttext_suggestions(query, topn=topn)
            for word, score in ft_suggestions:
                if word in results:
                    results[word] += weight_fasttext * score
                else:
                    results[word] = weight_fasttext * score
        
        # 결과 정렬 및 반환
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_results[:topn]]

def save_model(model, path: str):
    """모델 저장"""
    model.save(path)
    print(f"✅ 모델 저장 완료: {path}")

def load_model(path: str):
    """모델 로드"""
    model = Word2Vec.load(path)
    print(f"✅ 모델 로드 완료: {path}")
    return model
