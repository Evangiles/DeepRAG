"""
Context 분할 유틸리티 - QA 데이터셋의 context를 점진적으로 제공
"""

from typing import List, Tuple
import re

class ContextSplitter:
    """QA context를 점진적으로 제공하기 위한 분할기"""
    
    def __init__(self, num_chunks: int = 2):
        """
        Args:
            num_chunks: context를 몇 개로 나눌지 (기본값: 2, BTS max_steps=2에 맞춤)
        """
        self.num_chunks = num_chunks
    
    def split_context(self, context: str) -> List[str]:
        """
        Context를 num_chunks개로 분할
        
        Args:
            context: 원본 context 문자열
            
        Returns:
            분할된 context 리스트 [chunk1, chunk2, chunk3]
        """
        if not context or not context.strip():
            return [""] * self.num_chunks
        
        # 문장 단위로 분할 시도
        sentences = self._split_into_sentences(context)
        
        if len(sentences) <= 1:
            # 문장이 1개 이하면 글자 단위로 분할
            return self._split_by_chars(context)
        else:
            # 문장 단위로 고르게 분할 (문장이 적어도 시도)
            return self._split_by_sentences(sentences)
    
    def get_progressive_contexts(self, context: str) -> List[str]:
        """
        비누적(Non-cumulative) 컨텍스트 리스트 반환
        Returns: [chunk1, chunk2]
        """
        chunks = self.split_context(context)
        return [c.strip() for c in chunks if c.strip()]
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """한국어 문장 분할"""
        # 한국어 문장 구분 패턴 - 숫자.숫자% 패턴 보호
        # 먼저 숫자.숫자% 패턴을 특수 토큰으로 치환
        import re
        
        # 숫자.숫자% 패턴을 찾아서 매핑 생성
        percent_matches = re.findall(r'(\d+\.\d+%)', text)
        
        # 각 퍼센트 값을 고유 토큰으로 보호
        protected_text = text
        placeholders = {}
        for i, percent in enumerate(percent_matches):
            placeholder = f'<PERCENT_PLACEHOLDER_{i}>'
            protected_text = protected_text.replace(percent, placeholder, 1)  # 첫 번째 매치만 교체
            placeholders[placeholder] = percent
        
        # 문장 구분 패턴 적용
        sentence_pattern = r'[.!?][\s]+|[\n]+|[。．！？][\s]*'
        sentences = re.split(sentence_pattern, protected_text)
        
        # 보호된 패턴 복원
        sentences = []
        for s in re.split(sentence_pattern, protected_text):
            if s.strip():
                restored = s
                for placeholder, original in placeholders.items():
                    restored = restored.replace(placeholder, original)
                sentences.append(restored.strip())
        
        return sentences
    
    def _split_by_sentences(self, sentences: List[str]) -> List[str]:
        """문장 단위로 고르게 분할"""
        total_sentences = len(sentences)
        chunk_size = total_sentences // self.num_chunks
        
        chunks = []
        for i in range(self.num_chunks):
            start_idx = i * chunk_size
            if i == self.num_chunks - 1:
                # 마지막 청크는 남은 모든 문장 포함
                end_idx = total_sentences
            else:
                end_idx = start_idx + chunk_size
            
            chunk_sentences = sentences[start_idx:end_idx]
            chunks.append('. '.join(chunk_sentences))
        
        return chunks
    
    def _split_by_chars(self, text: str) -> List[str]:
        """문자 단위로 분할 (문장이 적을 때)"""
        text_length = len(text)
        chunk_size = text_length // self.num_chunks
        
        chunks = []
        for i in range(self.num_chunks):
            start_idx = i * chunk_size
            if i == self.num_chunks - 1:
                # 마지막 청크는 남은 모든 문자 포함
                end_idx = text_length
            else:
                end_idx = start_idx + chunk_size
                # 숫자나 퍼센트가 잘리지 않도록 조정
                while end_idx < text_length and end_idx > start_idx + 10:
                    if text[end_idx-1:end_idx+2] in ['%', '.%'] or (
                        text[end_idx-1].isdigit() and end_idx < text_length and 
                        (text[end_idx] == '.' or text[end_idx] == '%')
                    ):
                        end_idx += 2  # 숫자.% 또는 숫자% 포함
                        break
                    end_idx -= 1
                    if not text[end_idx-1].isdigit():
                        break
            
            chunk = text[start_idx:end_idx]
            chunks.append(chunk)
        
        return chunks


class GoldContextRetriever:
    """QA 데이터셋의 gold context를 점진적으로 제공하는 검색기"""
    
    def __init__(self, num_chunks: int = 2):
        self.splitter = ContextSplitter(num_chunks)
        self.current_qa = None
        self.progressive_contexts = None
    
    def initialize_qa(self, qa_sample: dict):
        """QA 샘플 초기화"""
        import logging
        logger = logging.getLogger(__name__)
        
        self.current_qa = qa_sample
        context = qa_sample.get('context', '')
        self.progressive_contexts = self.splitter.get_progressive_contexts(context)
        
    
    def retrieve_next_chunk(self, query: str = "", h: List = None) -> List[str]:
        """
        다음 context 청크를 반환 (DeepRAG retrieval 함수 대체)
        
        Args:
            query: BTS에서 전달하는 쿼리 (사용하지 않지만 호환성을 위해 필요)
            h: BTS 경로 (이 경로에서 이미 수행된 retrieve 횟수를 계산용)
            
        Returns:
            경로별 검색 횟수에 해당하는 context를 document 형태로 반환
        """
        import logging
        logger = logging.getLogger(__name__)
        
        # 경로 h에서 이미 수행된 retrieve 횟수 계산
        retrieve_count = 0
        if h and len(h) > 1:  # h[0]은 원본 질문이므로 h[1:]부터 확인
            for item in h[1:]:
                if isinstance(item, tuple) and len(item) == 2:
                    _, r = item
                    # r이 (d, a) 형태면 retrieve 분기
                    if isinstance(r, tuple) and len(r) == 2:
                        retrieve_count += 1
        
        # 현재 retrieve 호출은 retrieve_count번째 검색 (0-based)
        if not self.progressive_contexts or retrieve_count >= len(self.progressive_contexts):
            return ["더 이상 검색할 정보가 없습니다."]
        
        current_context = self.progressive_contexts[retrieve_count]
        step_number = retrieve_count + 1  # 출력용 (1-based)
        
        
        # document 형태로 반환
        return [f"검색된 문서 {step_number}: {current_context}"]
    
    def get_full_context(self) -> str:
        """전체 context 반환 (디버깅용)"""
        if self.current_qa:
            return self.current_qa.get('context', '')
        return ""
    
    def reset(self):
        """상태 초기화"""
        self.current_qa = None
        self.progressive_contexts = None


# 테스트용
if __name__ == "__main__":
    # 테스트 데이터
    test_context = """
    베이비 부머는 1946년부터 1964년 사이에 태어난 세대를 말한다. 
    2011년 조사에 따르면 베이비 부머 중 38.3%가 미성년 자녀를 두고 있었다.
    이들은 주로 50대 중반에서 60대 초반에 해당한다.
    은퇴 준비를 시작한 베이비 부머는 전체의 약 30% 정도로 조사됐다.
    """
    
    splitter = ContextSplitter(num_chunks=3)
    chunks = splitter.split_context(test_context)
    progressive = splitter.get_progressive_contexts(test_context)
    
    print("=== Context 분할 테스트 ===")
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}: {chunk}")
    
    print("\n=== 점진적 Context 테스트 ===")
    for i, context in enumerate(progressive, 1):
        print(f"Progressive {i}: {context}")