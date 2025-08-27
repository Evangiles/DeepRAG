"""
DeepRAG Retriever - 기존 벡터DB 인터페이스 활용
"""

from typing import List
import logging
from ...data.loaders import VectorDB
from ...configs import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

class DeepRAGRetriever:
    """
    논문의 R(q) 구현 - 외부 검색 함수
    기존 벡터DB 인터페이스 재사용
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: 설정 (None이면 기본값)
        """
        self.config = config or DEFAULT_CONFIG
        self.vector_db = None
        self._initialized = False
        
    def initialize(self):
        """벡터DB 로딩"""
        if self._initialized:
            return
            
        logger.info(f"Retriever 초기화: {self.config.data.vectordb_path}")
        
        try:
            self.vector_db = VectorDB(self.config.data)
            self.vector_db.load_vector_database()  # 벡터DB 로드
            self.vector_db.load_embedding_model()  # BGE-M3 임베딩 모델 로드
            self._initialized = True
            logger.info("Retriever 초기화 완료")
        except Exception as e:
            logger.error(f"Retriever 초기화 실패: {e}")
            # Mock 구현으로 폴백
            self._initialized = True
    
    def retrieve(self, query: str) -> List[str]:
        """
        R(q) 구현 - 쿼리에 대한 문서 검색
        
        Args:
            query: 검색 쿼리 (서브쿼리)
            
        Returns:
            검색된 문서 리스트
        """
        self.initialize()
        
        if self.vector_db is None:
            # Mock 구현
            logger.warning("Mock retrieval 사용 중")
            return [
                f"Mock Document 1 for query: {query}",
                f"Mock Document 2 for query: {query}",
                f"Mock Document 3 for query: {query}"
            ]
        
        try:
            # 실제 벡터DB 검색
            results = self.vector_db.search(
                query=query,
                topk=self.config.retrieval.top_k  # top_k -> topk 수정
            )
            
            # 문서 내용 추출
            documents = []
            for result in results:
                if isinstance(result, dict) and 'content' in result:
                    documents.append(result['content'])
                elif isinstance(result, str):
                    documents.append(result)
                else:
                    documents.append(str(result))
            
            logger.debug(f"검색 완료: query='{query}', docs={len(documents)}")
            return documents
            
        except Exception as e:
            logger.error(f"검색 실패: {e}")
            # 에러 시 빈 리스트 반환
            return []