"""
QA 데이터셋 로더
"""

import json
from typing import List, Dict, Optional
from pathlib import Path

from ...utils import load_json
from ...configs import DataConfig

class QADataLoader:
    """QA 데이터셋 로더 클래스"""
    
    def __init__(self, config: DataConfig):
        self.config = config
        self.qa_data = None
        
    def load_qa_dataset(self, file_path: Optional[str] = None) -> List[Dict]:
        """
        QA 데이터셋 로드
        
        Args:
            file_path: 데이터셋 파일 경로 (없으면 config에서 가져옴)
            
        Returns:
            QA 쌍 리스트
        """
        if file_path is None:
            file_path = self.config.qa_dataset_path
            
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"QA 데이터셋 파일을 찾을 수 없습니다: {file_path}")
        
        print(f"📚 QA 데이터셋 로드 중: {file_path}")
        
        try:
            # JSON 파일 로드
            data = load_json(str(file_path))
            
            # QA 쌍 추출
            qa_pairs = []
            
            for doc in data['data']:
                doc_id = doc.get('doc_id', '')
                doc_title = doc.get('doc_title', '')
                doc_source = doc.get('doc_source', '')
                
                for paragraph in doc.get('paragraphs', []):
                    context_id = paragraph.get('context_id', '')
                    context = paragraph.get('context', '')
                    
                    for qa in paragraph.get('qas', []):
                        qa_pair = {
                            # 질문 정보
                            'qid': qa.get('question_id', ''),
                            'question': qa.get('question', ''),
                            'qa_type': qa.get('qa_type', 4),  # 4: 다지선다형
                            
                            # 정답 정보
                            'answer_text': qa['answer'].get('text', ''),
                            'answer_source': qa['answer'].get('source', ''),
                            'clue_text': qa['answer'].get('clue_text', ''),
                            'options': qa['answer'].get('options', []),
                            
                            # 문서 정보
                            'doc_id': doc_id,
                            'doc_title': doc_title,
                            'doc_source': doc_source,
                            'context_id': context_id,
                            'context': context,
                        }
                        qa_pairs.append(qa_pair)
            
            self.qa_data = qa_pairs
            
            print(f"✅ QA 데이터셋 로드 완료:")
            print(f"   - 총 QA 쌍 수: {len(qa_pairs):,}개")
            print(f"   - 문서 수: {len(data['data']):,}개")
            
            # 데이터 통계 출력
            self._print_dataset_stats(qa_pairs)
            
            return qa_pairs
            
        except Exception as e:
            print(f"❌ QA 데이터셋 로드 실패: {e}")
            raise
    
    def _print_dataset_stats(self, qa_pairs: List[Dict]):
        """데이터셋 통계 출력"""
        if not qa_pairs:
            return
        
        # 문서별 통계
        doc_counts = {}
        for qa in qa_pairs:
            doc_title = qa.get('doc_title', 'Unknown')
            doc_counts[doc_title] = doc_counts.get(doc_title, 0) + 1
        
        print(f"   - 상위 5개 문서별 QA 수:")
        for doc_title, count in sorted(doc_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"     • {doc_title}: {count}개")
        
        # 답변 길이 분포
        answer_lengths = [len(qa['answer_text']) for qa in qa_pairs if qa['answer_text']]
        if answer_lengths:
            avg_length = sum(answer_lengths) / len(answer_lengths)
            print(f"   - 평균 답변 길이: {avg_length:.1f}자")
    
    def get_sample_by_id(self, qid: str) -> Optional[Dict]:
        """QID로 특정 샘플 조회"""
        if self.qa_data is None:
            raise ValueError("QA 데이터가 로드되지 않았습니다. load_qa_dataset()을 먼저 실행하세요.")
        
        for qa in self.qa_data:
            if qa['qid'] == qid:
                return qa
        return None
    
    def get_samples_by_doc(self, doc_title: str) -> List[Dict]:
        """문서별 QA 샘플 조회"""
        if self.qa_data is None:
            raise ValueError("QA 데이터가 로드되지 않았습니다. load_qa_dataset()을 먼저 실행하세요.")
        
        return [qa for qa in self.qa_data if qa['doc_title'] == doc_title]
    
    def filter_by_answer_type(self, answer_pattern: str) -> List[Dict]:
        """답변 패턴으로 필터링 (예: 퍼센트, 숫자 등)"""
        if self.qa_data is None:
            raise ValueError("QA 데이터가 로드되지 않았습니다.")
        
        import re
        
        if answer_pattern == "percentage":
            pattern = r'\d+\.?\d*%'
        elif answer_pattern == "number":
            pattern = r'\d+'
        else:
            pattern = answer_pattern
        
        filtered_data = []
        for qa in self.qa_data:
            if re.search(pattern, qa['answer_text']):
                filtered_data.append(qa)
        
        return filtered_data
    
    def create_train_test_split(self, test_ratio: float = 0.2, seed: int = 42) -> tuple[List[Dict], List[Dict]]:
        """훈련/테스트 분할"""
        if self.qa_data is None:
            raise ValueError("QA 데이터가 로드되지 않았습니다.")
        
        import random
        random.seed(seed)
        
        data_copy = self.qa_data.copy()
        random.shuffle(data_copy)
        
        split_idx = int(len(data_copy) * (1 - test_ratio))
        train_data = data_copy[:split_idx]
        test_data = data_copy[split_idx:]
        
        print(f"📊 데이터 분할 완료:")
        print(f"   - 훈련 데이터: {len(train_data):,}개")
        print(f"   - 테스트 데이터: {len(test_data):,}개")
        
        return train_data, test_data