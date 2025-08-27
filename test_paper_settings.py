#!/usr/bin/env python3
"""
논문 미명시 항목 설정 테스트
ChatGPT 권장안의 실용적 작동 확인
"""

import sys
sys.path.append('.')

from deeprag.configs.paper_settings import (
    AnswerValidator, BudgetManager, CoC_Config, DEFAULT_SETTINGS
)

def test_answer_validation():
    """정답 판정 테스트 (IsEqual 구현)"""
    print("🧪 Answer Validation 테스트")
    validator = AnswerValidator()
    
    test_cases = [
        # (predicted, gold, expected_result)
        ("38.3%", "38.30%", True),       # 숫자 허용오차
        ("38.3%", "38.4%", True),        # 0.1 오차 허용  
        ("38.3%", "39.0%", False),       # 0.7 오차 불허
        ("베이비부머", "베이비부머", True),    # 정확일치
        ("베이비부머", "베이비 부머", False),  # 공백 차이
        ("23", "23.0", True),            # 정수/소수 허용
        ("베이비부머세대", "베이비 부머 세대", False), # 띄어쓰기 불일치
    ]
    
    for pred, gold, expected in test_cases:
        result = validator.is_equal(pred, gold)
        status = "✅" if result == expected else "❌"
        print(f"   {status} '{pred}' vs '{gold}' → {result} (expected: {expected})")
    
    print()

def test_budget_management():
    """예산 관리 테스트 (T 자동조정)"""
    print("📊 Budget Management 테스트")
    budget_mgr = BudgetManager()
    
    # BTS 성공 궤적 길이 시뮬레이션
    trajectory_lengths = [2, 2, 3, 3, 3, 4, 4, 5, 6]  # p95 ≈ 5.8
    for length in trajectory_lengths:
        budget_mgr.record_trajectory_length(length)
    
    old_budget = budget_mgr.settings.max_steps_T
    new_budget = budget_mgr.auto_tune_budget()
    
    print(f"   예산 조정: {old_budget} → {new_budget}")
    print(f"   종료 조건: step=7 → {budget_mgr.should_terminate_by_budget(7)}")
    print(f"   종료 조건: step=3 → {budget_mgr.should_terminate_by_budget(3)}")
    print()

def test_coc_configuration():
    """CoC 설정 테스트 (β 스윕)"""
    print("🔧 CoC Configuration 테스트")
    
    # 기본 DPO 설정
    dpo_config = CoC_Config.get_dpo_config()
    print(f"   기본 DPO 설정: {dpo_config}")
    
    # β 스윕 설정들
    sweep_configs = CoC_Config.get_beta_sweep_configs()
    print("   β 스윕 설정:")
    for i, config in enumerate(sweep_configs):
        print(f"     {i+1}) β={config['beta']}")
    print()

def test_full_integration():
    """전체 통합 테스트"""
    print("🚀 통합 설정 테스트")
    
    from deeprag.configs.config import load_config
    
    # 기본 설정 로드
    config = load_config()
    
    print(f"   Base Model: {config.model.base_model}")
    print(f"   BTS Max Steps: {config.bts.max_steps_T}")  
    print(f"   CoC Beta: {config.stage2_coc.beta}")
    print(f"   Retrieval Top-K: {config.retrieval.top_k}")
    print(f"   Answer Tolerance: {config.answer_validation.exact_match_tolerance}")
    
    # 논문 설정 확인
    paper_settings = config.paper_settings
    print(f"   Paper Settings Auto-tune: {paper_settings.auto_tune_budget}")
    print(f"   Paper Settings Beta Sweep: {paper_settings.coc_beta_sweep}")
    print()

def main():
    """전체 테스트 실행"""
    print("=== DeepRAG Paper-Faithful Settings Test ===\n")
    
    test_answer_validation()
    test_budget_management()  
    test_coc_configuration()
    test_full_integration()
    
    print("✅ 모든 설정 테스트 완료!")
    print("\n📝 논문 미명시 항목 결정안:")
    print("   1) IsEqual: 정확일치 + 숫자 허용오차 (±0.1 or ±0.5%)")
    print("   2) Budget T: 시작값 4 → p95 기반 자동조정")
    print("   3) CoC β: 기본값 0.1, π_ref=Stage-I")

if __name__ == "__main__":
    main()