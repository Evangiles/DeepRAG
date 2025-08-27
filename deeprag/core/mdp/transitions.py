"""
MDP 상태 전이 - DESIGN_SPEC.md §2 전이 정의 그대로
"""

from typing import List
from .structures import RAGState, RAGAction, Step

class StateTransition:
    """
    논문 §2 전이 정의:
    - parametric: 문서 없이 a_{t+1} 생성 → s_{t+1} = s_t + [(q_{t+1}, a_{t+1})]
    - retrieve: d_{t+1} = R(q_{t+1}) 검색 후 a_{t+1} 생성 → s_{t+1} = s_t + [(q_{t+1}, (d_{t+1}, a_{t+1}))]
    - terminate: 최종답 o 생성 후 종료
    """
    
    @staticmethod
    def apply_parametric_transition(
        state: RAGState, 
        subquery: str, 
        intermediate_answer: str
    ) -> RAGState:
        """
        parametric 전이: s_{t+1} = s_t + [(q_{t+1}, a_{t+1})]
        - 문서 없이 중간답 생성
        """
        step = Step(q=subquery, docs=None, a=intermediate_answer)
        return state.add_step(step)
    
    @staticmethod
    def apply_retrieve_transition(
        state: RAGState,
        subquery: str,
        retrieved_docs: List[str],
        intermediate_answer: str
    ) -> RAGState:
        """
        retrieve 전이: s_{t+1} = s_t + [(q_{t+1}, (d_{t+1}, a_{t+1}))]
        - 검색 후 문서 기반 중간답 생성
        """
        step = Step(q=subquery, docs=retrieved_docs, a=intermediate_answer)
        return state.add_step(step)
    
    @staticmethod
    def is_terminal_state(state: RAGState, max_steps: int) -> bool:
        """
        종료 상태 판정
        - length(h) > T 조건 (논문 Algorithm 1)
        """
        return len(state.trajectory) >= max_steps
    
    @staticmethod  
    def get_transition_type(action: RAGAction) -> str:
        """행동에 따른 전이 타입 반환"""
        if action.should_terminate:
            return "terminate"
        elif action.should_retrieve:
            return "retrieve"
        else:
            return "parametric"