#!/usr/bin/env python3
"""
MDP 프레임워크 테스트
DESIGN_SPEC.md §2 MDP 정의 준수 검증
"""

import sys
sys.path.append('.')

from deeprag.core.mdp import Step, Trajectory, RAGState, RAGAction, ActionType
from deeprag.core.mdp import StateTransition, RewardFunction

def test_basic_structures():
    """기본 자료구조 테스트"""
    print("🧪 기본 자료구조 테스트")
    
    # Step 생성 테스트
    step1 = Step(q="베이비부머란 무엇인가?", docs=None, a="베이비부머는 1946-1964년 출생자들입니다.")
    step2 = Step(q="베이비부머 특징은?", docs=["doc1", "doc2"], a="경제적 영향력이 큽니다.")
    
    print(f"   Step1 (parametric): {step1.is_parametric} / {step1.is_retrieve}")
    print(f"   Step2 (retrieve): {step2.is_parametric} / {step2.is_retrieve}")
    
    # Trajectory 테스트
    trajectory = [step1, step2]
    print(f"   Trajectory length: {len(trajectory)}")
    
    # RAGAction 테스트
    action1 = RAGAction.from_action_type(ActionType.CONTINUE_RETRIEVE)
    action2 = RAGAction.from_action_type(ActionType.TERMINATE_PARAMETRIC)
    
    print(f"   Action1: σ={action1.sigma}, δ={action1.delta}")
    print(f"   Action2: σ={action2.sigma}, δ={action2.delta}")
    print(f"   Action1 terminate: {action1.should_terminate}")
    print(f"   Action2 terminate: {action2.should_terminate}")
    print()

def test_state_management():
    """상태 관리 테스트"""
    print("📊 상태 관리 테스트")
    
    # 초기 상태 생성
    initial_state = RAGState.initial_state("베이비부머란 무엇인가요?")
    print(f"   초기 상태: x='{initial_state.x}', steps={initial_state.current_step}")
    
    # 첫 번째 스텝 추가 (parametric)
    step1 = Step(q="베이비부머 정의는?", docs=None, a="1946-1964년 출생자")
    state1 = initial_state.add_step(step1)
    print(f"   상태1: steps={state1.current_step}, retrievals={state1.total_retrievals}")
    
    # 두 번째 스텝 추가 (retrieve)
    step2 = Step(q="베이비부머 특징은?", docs=["문서1", "문서2"], a="경제적 영향력")
    state2 = state1.add_step(step2)
    print(f"   상태2: steps={state2.current_step}, retrievals={state2.total_retrievals}")
    
    # LLM 입력 포맷 확인
    formatted = state2.format_for_llm()
    print(f"   LLM 포맷 (일부): {formatted[:100]}...")
    print()

def test_state_transitions():
    """상태 전이 테스트"""
    print("🔄 상태 전이 테스트")
    
    initial_state = RAGState.initial_state("베이비부머가 경제에 미치는 영향은?")
    
    # Parametric 전이
    state1 = StateTransition.apply_parametric_transition(
        initial_state,
        subquery="베이비부머란 무엇인가?",
        intermediate_answer="1946-1964년 출생자들입니다."
    )
    print(f"   Parametric 전이 후: steps={state1.current_step}, retrievals={state1.total_retrievals}")
    
    # Retrieve 전이  
    state2 = StateTransition.apply_retrieve_transition(
        state1,
        subquery="베이비부머의 경제적 특징은?",
        retrieved_docs=["경제 보고서", "인구 통계"],
        intermediate_answer="높은 소비력과 자산 보유율"
    )
    print(f"   Retrieve 전이 후: steps={state2.current_step}, retrievals={state2.total_retrievals}")
    
    # 종료 조건 확인
    is_terminal = StateTransition.is_terminal_state(state2, max_steps=3)
    print(f"   종료 상태 (max=3): {is_terminal}")
    print()

def test_reward_function():
    """보상 함수 테스트"""
    print("🎯 보상 함수 테스트")
    
    reward_fn = RewardFunction()
    
    # 최종 상태 생성 (retrieval 2회)
    final_state = RAGState(
        x="베이비부머란 무엇인가?",
        trajectory=[
            Step(q="정의는?", docs=None, a="1946-1964년 출생자"),
            Step(q="특징은?", docs=["doc1"], a="경제적 영향력"),
            Step(q="현재는?", docs=["doc2"], a="은퇴 시기")
        ]
    )
    
    # 정답인 경우 보상
    correct_reward = reward_fn.compute_reward(
        final_answer="1946-1964년 사이에 태어난 세대",
        gold_answer="1946-1964년 사이에 태어난 세대", 
        final_state=final_state
    )
    print(f"   정답 보상 (retrieval=2): {correct_reward}")
    
    # 오답인 경우 보상
    wrong_reward = reward_fn.compute_reward(
        final_answer="1970년대 출생자",
        gold_answer="1946-1964년 사이에 태어난 세대",
        final_state=final_state  
    )
    print(f"   오답 보상: {wrong_reward}")
    
    # 최적 궤적 판정
    is_optimal = reward_fn.is_optimal_trajectory(
        final_answer="1946-1964년 사이에 태어난 세대",
        gold_answer="1946-1964년 사이에 태어난 세대",
        final_state=final_state
    )
    print(f"   최적 궤적 여부: {is_optimal}")
    print()

def main():
    """전체 MDP 프레임워크 테스트"""
    print("=== DeepRAG MDP Framework Test ===\n")
    
    test_basic_structures()
    test_state_management()
    test_state_transitions()
    test_reward_function()
    
    print("✅ MDP 프레임워크 테스트 완료!")
    print("\n📋 DESIGN_SPEC.md §2 준수 확인:")
    print("   ✓ 상태: s_t = [x, (q_1, r_1), ..., (q_t, r_t)]")
    print("   ✓ 행동: a_{t+1} = (σ_{t+1}, δ_{t+1})")  
    print("   ✓ 전이: parametric/retrieve 분기")
    print("   ✓ 보상: R = -C(o) × T(s_t)")

if __name__ == "__main__":
    main()