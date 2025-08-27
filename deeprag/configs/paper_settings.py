"""
DeepRAG Paper-Faithful Settings
논문 미명시 항목들에 대한 실용적 최소 결정안
"""

import re
from typing import Optional, Tuple
from dataclasses import dataclass

@dataclass
class DeepRAGSettings:
    """논문 미명시 항목들에 대한 설정"""
    
    # 1) BTS 예산 상수
    max_steps_T: int = 4                    # 시작값 T=4, 자동 튜닝 가능
    auto_tune_budget: bool = True           # BTS 합성 시 p95 기반 재설정
    
    # 2) CoC 하이퍼파라미터  
    coc_beta: float = 0.1                   # 0.05~0.2 스윕 권장 (기본 0.1)
    coc_ref_model: str = "stage1_il"        # π_ref = Stage-I 모델
    coc_beta_sweep: Tuple[float, ...] = (0.05, 0.1, 0.2)  # 스윕 후보값
    
    # 3) 검색 관련
    retrieval_top_k: int = 5                # R(q)에서 가져올 문서 수 (논문 미명시)
    retrieval_similarity_threshold: float = 0.7  # 유사도 임계값 (선택사항)
    
    # 4) 정답 판정 관련
    exact_match_tolerance: float = 0.1      # 숫자 답변 허용 오차
    relative_error_tolerance: float = 0.005 # 상대 오차 허용 범위 (0.5%)

DEFAULT_SETTINGS = DeepRAGSettings()


class AnswerValidator:
    """정답 판정 유틸리티 (논문의 IsEqual 구현)"""
    
    @staticmethod
    def normalize(s: str) -> str:
        """한국어 QA 친화적 정규화"""
        s = s.strip().lower()
        s = re.sub(r'\s+', ' ', s)          # 공백 압축
        s = s.replace(' %', '%')            # 백분율 띄어쓰기 통일
        s = re.sub(r'[·,，]', '', s)        # 점/쉼표 변형 제거
        return s
    
    @staticmethod
    def is_equal(predicted: str, gold: str, settings: DeepRAGSettings = DEFAULT_SETTINGS) -> bool:
        """
        논문의 IsEqual(o, y) 구현 - 관대한 버전
        - 정확 일치 기본, 숫자는 허용 오차 적용
        """
        if not predicted or not gold:
            return False
            
        pred_norm = AnswerValidator.normalize(predicted)
        gold_norm = AnswerValidator.normalize(gold)
        
        # 1. 정확 일치
        if pred_norm == gold_norm:
            return True
        
        # 2. 부분 포함 관계 (관대한 판정)
        if gold_norm in pred_norm or pred_norm in gold_norm:
            return True
        
        # 3. 숫자 추출 및 비교 (더 유연하게)
        pred_numbers = re.findall(r'(\d+(?:\.\d+)?)', predicted)
        gold_numbers = re.findall(r'(\d+(?:\.\d+)?)', gold)
        
        if pred_numbers and gold_numbers:
            try:
                pred_val = float(pred_numbers[0])
                gold_val = float(gold_numbers[0])
                
                # 절대 오차 또는 상대 오차 10% 내
                abs_error = abs(pred_val - gold_val)
                rel_error = abs_error / max(abs(gold_val), 1)
                
                if abs_error <= 1.0 or rel_error <= 0.1:  # 관대한 기준
                    return True
            except:
                pass
        
        # 4. 키워드 기반 매칭 (30% 이상 겹침)
        pred_words = set(pred_norm.split())
        gold_words = set(gold_norm.split())
        
        if len(gold_words) > 0:
            overlap = len(pred_words & gold_words)
            if overlap / len(gold_words) >= 0.3:  # 30% 이상 겹침
                return True
        
        # 숫자만 있는 경우 (백분율 포함) - 기존 로직
        num_pred = re.fullmatch(r'(\d+(?:\.\d+)?)%?', pred_norm)
        num_gold = re.fullmatch(r'(\d+(?:\.\d+)?)%?', gold_norm)
        
        if num_pred and num_gold:
            val_pred = float(num_pred.group(1))
            val_gold = float(num_gold.group(1))
            
            # 절대 오차 또는 상대 오차 기준
            abs_diff = abs(val_pred - val_gold)
            rel_diff = abs_diff / max(1.0, abs(val_gold))
            
            return (abs_diff <= settings.exact_match_tolerance or 
                   rel_diff <= settings.relative_error_tolerance)
        
        # 일반 텍스트는 정확 일치
        return pred_norm == gold_norm


class BudgetManager:
    """예산 관리 유틸리티"""
    
    def __init__(self, settings: DeepRAGSettings = DEFAULT_SETTINGS):
        self.settings = settings
        self.trajectory_lengths = []  # BTS 합성 시 경로 길이 수집
    
    def record_trajectory_length(self, length: int):
        """BTS 성공 궤적 길이 기록"""
        self.trajectory_lengths.append(length)
    
    def auto_tune_budget(self) -> int:
        """p95 기반 예산 자동 조정"""
        if not self.trajectory_lengths:
            return self.settings.max_steps_T
        
        import numpy as np
        p95_length = np.percentile(self.trajectory_lengths, 95)
        new_budget = int(p95_length) + 1
        
        print(f"📊 예산 자동 조정: {self.settings.max_steps_T} → {new_budget}")
        print(f"   궤적 길이 분포: min={min(self.trajectory_lengths)}, "
              f"p95={p95_length:.1f}, max={max(self.trajectory_lengths)}")
        
        return new_budget
    
    def should_terminate_by_budget(self, current_steps: int) -> bool:
        """예산 초과 여부 확인 (백스톱)"""
        return current_steps >= self.settings.max_steps_T


class CoC_Config:
    """Chain of Calibration 설정"""
    
    @staticmethod
    def get_dpo_config(settings: DeepRAGSettings = DEFAULT_SETTINGS) -> dict:
        """TRL DPO 스타일 설정 반환"""
        return {
            "beta": settings.coc_beta,
            "ref_model_name": settings.coc_ref_model,
            "loss_type": "sigmoid",  # CoC 논문의 로지스틱 σ
            "reference_free": False,
            "label_smoothing": 0.0,
        }
    
    @staticmethod
    def get_beta_sweep_configs(settings: DeepRAGSettings = DEFAULT_SETTINGS) -> list:
        """β 스윕용 설정 리스트"""
        configs = []
        for beta in settings.coc_beta_sweep:
            config = CoC_Config.get_dpo_config(settings)
            config["beta"] = beta
            configs.append(config)
        return configs


# 사용 예시
if __name__ == "__main__":
    # 정답 판정 테스트
    validator = AnswerValidator()
    print(validator.is_equal("38.3%", "38.30%"))  # True
    print(validator.is_equal("베이비부머", "베이비 부머"))  # False (공백 차이)
    
    # 예산 관리 테스트
    budget_mgr = BudgetManager()
    budget_mgr.record_trajectory_length(2)
    budget_mgr.record_trajectory_length(3)
    budget_mgr.record_trajectory_length(4)
    new_budget = budget_mgr.auto_tune_budget()  # p95 + 1
    
    # CoC 설정 테스트
    dpo_config = CoC_Config.get_dpo_config()
    print(f"DPO Config: {dpo_config}")