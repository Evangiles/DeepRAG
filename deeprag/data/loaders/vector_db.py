"""
벡터 DB 인터페이스 (interactive_vector_search.py 기반)
"""

import json
import numpy as np
import torch
import faiss
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from sentence_transformers import SentenceTransformer

from ...utils import load_json, get_device, Timer
from ...configs import DataConfig

class VectorDB:
    """벡터 DB 래퍼 클래스 (기존 interactive_vector_search.py 기반)"""
    
    def __init__(self, config: DataConfig):
        self.data_config = config  # DeepRAG 설정
        self.db_path = Path(config.vectordb_path)
        
        # 초기화 (interactive_vector_search.py와 동일)
        self.model = None
        self.index = None
        self.metadata = None  # chunks_data.json (실제 청크 데이터)
        self.config = None    # metadata.json (설정 정보)  
        self.device = None
        
    def load_embedding_model(self, model_name: Optional[str] = None) -> None:
        """임베딩 모델 로드"""
        if model_name is None:
            model_name = self.data_config.embedding_model_name
            
        print(f"🚀 임베딩 모델 로드 중: {model_name}")
        
        try:
            self.model = SentenceTransformer(model_name)
            
            # 디바이스 설정 (interactive_vector_search.py와 동일하게 CPU 우선)
            self.device = "cpu"
            print(f"   ✅ CPU 모드 (벡터DB 호환성을 위해)")
                
        except Exception as e:
            print(f"❌ 임베딩 모델 로드 실패: {e}")
            raise
    
    def load_vector_database(self) -> None:
        """벡터 데이터베이스 로드"""
        print(f"📂 벡터 DB 로드 중: {self.db_path}")
        
        if not self.db_path.exists():
            raise FileNotFoundError(f"벡터 DB 경로를 찾을 수 없습니다: {self.db_path}")
        
        try:
            # 1. 메타데이터 로드 (설정 정보 포함) - interactive_vector_search.py와 동일
            metadata_file = self.db_path / "metadata.json"
            with open(metadata_file, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            
            unified_info = self.config.get('unified_db_info', {})
            print(f"   📊 총 벡터 수: {unified_info.get('total_vectors', 'Unknown'):,}개")
            print(f"   📏 임베딩 차원: {unified_info.get('embedding_dimension', 'Unknown')}차원")
            
            # 2. FAISS 인덱스 로드
            index_file = self.db_path / "faiss_index.bin"
            self.index = faiss.read_index(str(index_file))
            print(f"   ✅ FAISS 인덱스 로드 완료: {self.index.ntotal:,}개 벡터")
            
            # 3. 청크 데이터 로드 (메타데이터 역할) - interactive_vector_search.py와 동일
            chunks_file = self.db_path / "chunks_data.json"
            with open(chunks_file, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            print(f"   ✅ 청크 데이터 로드 완료: {len(self.metadata):,}개 항목")
            
            # 데이터 일관성 확인
            if self.index.ntotal != len(self.metadata):
                print(f"⚠️ 경고: 인덱스 벡터 수({self.index.ntotal})와 청크 데이터 수({len(self.metadata)})가 다릅니다.")
            
        except Exception as e:
            print(f"❌ 벡터 DB 로드 실패: {e}")
            raise
    
    def encode_query(self, query: str) -> np.ndarray:
        """쿼리 텍스트를 임베딩으로 변환"""
        if self.model is None:
            raise ValueError("임베딩 모델이 로드되지 않았습니다. load_embedding_model()을 먼저 실행하세요.")
        
        try:
            embedding = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                device=self.device
            )
            return embedding[0]
            
        except Exception as e:
            print(f"❌ 쿼리 임베딩 실패: {e}")
            raise
    
    def search(self, query: Union[str, np.ndarray], topk: int = 5) -> List[Dict]:
        """
        벡터 검색 수행 (interactive_vector_search.py와 동일한 방식)
        
        Args:
            query: 검색 쿼리 (문자열 또는 임베딩 벡터)
            topk: 반환할 상위 결과 수
            
        Returns:
            검색 결과 리스트
        """
        if self.index is None or self.metadata is None:
            raise ValueError("벡터 DB가 로드되지 않았습니다. load_vector_database()를 먼저 실행하세요.")
        
        # 쿼리 임베딩 생성
        if isinstance(query, str):
            query_embedding = self.encode_query(query)
        else:
            query_embedding = query
        
        try:
            # FAISS 검색 (interactive_vector_search.py와 동일한 방식)
            scores, indices = self.index.search(
                query_embedding.reshape(1, -1).astype(np.float32), 
                topk
            )
            
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                score = float(scores[0][i])
                
                if idx >= 0 and idx < len(self.metadata):
                    result = {
                        'rank': i + 1,
                        'index': int(idx),
                        'score': score,
                        'metadata': self.metadata[idx].copy()
                    }
                    results.append(result)
            
            return results
            
        except Exception as e:
            print(f"❌ 벡터 검색 실패: {e}")
            raise
    
    def search_with_filter(self, query: str, topk: int = 5, 
                          law_name: Optional[str] = None,
                          min_score: float = 0.0) -> List[Dict]:
        """
        필터 조건을 적용한 검색
        
        Args:
            query: 검색 쿼리
            topk: 반환할 상위 결과 수  
            law_name: 특정 법률명으로 필터링
            min_score: 최소 유사도 점수
            
        Returns:
            필터링된 검색 결과
        """
        # 기본 검색 수행 (더 많은 결과로 검색 후 필터링)
        initial_results = self.search(query, topk * 3)  
        
        filtered_results = []
        for result in initial_results:
            # 점수 필터링
            if result['score'] < min_score:
                continue
                
            # 법률명 필터링
            if law_name and result.get('law_name', '') != law_name:
                continue
                
            filtered_results.append(result)
            
            # 원하는 수만큼 모이면 중단
            if len(filtered_results) >= topk:
                break
        
        return filtered_results
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict]:
        """청크 ID로 특정 청크 조회"""
        if self.metadata is None:
            raise ValueError("청크 데이터가 로드되지 않았습니다.")
        
        for chunk in self.metadata:
            if chunk.get('global_chunk_id') == chunk_id or chunk.get('id') == chunk_id:
                return chunk
        return None
    
    def get_chunks_by_law(self, law_name: str) -> List[Dict]:
        """특정 법률의 모든 청크 조회"""
        if self.metadata is None:
            raise ValueError("청크 데이터가 로드되지 않았습니다.")
        
        return [chunk for chunk in self.metadata if chunk.get('law_name') == law_name]
    
    def get_statistics(self) -> Dict:
        """벡터 DB 통계 정보"""
        stats = {}
        
        if self.config:
            stats.update(self.config)
        
        if self.index:
            stats['index_vector_count'] = self.index.ntotal
        
        if self.metadata:
            stats['chunks_count'] = len(self.metadata)
            
            # 법률별 분포
            law_counts = {}
            for chunk in self.metadata:
                law_name = chunk.get('law_name', 'Unknown')
                law_counts[law_name] = law_counts.get(law_name, 0) + 1
            
            stats['law_distribution'] = dict(sorted(law_counts.items(), key=lambda x: x[1], reverse=True))
        
        return stats
    
    def benchmark_search_speed(self, query: str, iterations: int = 10) -> Dict:
        """검색 속도 벤치마크"""
        if self.index is None:
            raise ValueError("벡터 DB가 로드되지 않았습니다.")
        
        # 쿼리 임베딩 미리 계산
        query_embedding = self.encode_query(query)
        
        # 임베딩 시간 측정
        embedding_times = []
        for _ in range(iterations):
            with Timer() as t:
                self.encode_query(query)
            embedding_times.append(t.elapsed())
        
        # 검색 시간 측정  
        search_times = []
        for _ in range(iterations):
            with Timer() as t:
                self.index.search(query_embedding.reshape(1, -1).astype(np.float32), 5)
            search_times.append(t.elapsed())
        
        return {
            'embedding_time_avg': np.mean(embedding_times),
            'embedding_time_std': np.std(embedding_times),
            'search_time_avg': np.mean(search_times), 
            'search_time_std': np.std(search_times),
            'total_time_avg': np.mean(embedding_times) + np.mean(search_times)
        }
    
    def get_text_content(self, result: Dict) -> str:
        """검색 결과에서 텍스트 내용 추출 (interactive_vector_search.py와 동일)"""
        if 'metadata' in result:
            meta = result['metadata']
        else:
            meta = result
            
        # 통합 DB에서는 청크 데이터에 직접 텍스트가 포함됨
        if 'content' in meta and meta['content']:
            return meta['content']
        elif 'text' in meta and meta['text']:
            return meta['text']
        
        return '텍스트를 찾을 수 없음'

    def format_search_result(self, result: Dict, include_content: bool = True, 
                           max_content_length: int = 500) -> str:
        """검색 결과 포맷팅 (interactive_vector_search.py 스타일)"""
        if 'metadata' in result:
            meta = result['metadata']
            rank = result.get('rank', 'N/A')
            score = result.get('score', 0.0)
            index = result.get('index', 'N/A')
        else:
            meta = result
            rank = result.get('rank', 'N/A')
            score = result.get('score', 0.0)
            index = result.get('index', 'N/A')
        
        lines = []
        lines.append(f"🏆 순위: {rank}")
        lines.append(f"📊 유사도: {score:.4f}")
        lines.append(f"📍 인덱스: {index}")
        
        # 소스별 정보
        source_db = meta.get('source_db', 'unknown')
        if source_db == 'wikipedia':
            lines.append(f"📚 소스: Wikipedia")
            lines.append(f"🏷️ 도메인: {meta.get('domain', 'Unknown')}")
            if 'source_title' in meta:
                lines.append(f"📄 문서: {meta['source_title']}")
            elif 'title' in meta:
                lines.append(f"📄 문서: {meta['title']}")
        
        elif source_db == 'law':
            lines.append(f"🏛️ 소스: Law")
            if 'law_name' in meta:
                lines.append(f"📋 법령: {meta['law_name']}")
            if 'article_title' in meta:
                lines.append(f"📜 조항: {meta['article_title']}")
            elif 'title' in meta:
                lines.append(f"📜 조항: {meta['title']}")
        else:
            lines.append(f"❓ 소스: {source_db}")
            if 'domain' in meta:
                lines.append(f"🏷️ 도메인: {meta['domain']}")
        
        # 내용
        if include_content:
            text_content = self.get_text_content(result)
            if len(text_content) > max_content_length:
                text_content = text_content[:max_content_length] + "..."
            lines.append(f"📝 글자 수: {len(text_content):,}자")
            lines.append(f"📜 내용:\n{text_content}")
        
        return "\n".join(lines)