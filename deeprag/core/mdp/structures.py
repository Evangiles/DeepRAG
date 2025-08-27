"""
MDP 기본 자료구조 - DESIGN_SPEC.md §2, §3.1 그대로 구현
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
from enum import Enum

@dataclass
class Step:
    """
    논문 §3.1 자료구조 정의 그대로
    - q: 하위질문 (Follow up: ...)
    - docs: retrieve 분기면 문서 리스트, parametric이면 None  
    - a: 중간답 (Intermediate answer)
    """
    q: str                               # 하위질문
    docs: Optional[List[str]]            # retrieve 분기면 문서 리스트, 아니면 None
    a: str                               # 중간답 (Intermediate answer)

    @property
    def is_parametric(self) -> bool:
        """parametric 분기인지 확인"""
        return self.docs is None
    
    @property
    def is_retrieve(self) -> bool:
        """retrieve 분기인지 확인"""
        return self.docs is not None

# 논문에서 사용하는 trajectory 표현
Trajectory = List[Step]

class ActionType(Enum):
    """
    논문 §2 행동 정의: a_{t+1} = (σ_{t+1}, δ_{t+1})
    - σ ∈ {continue, terminate}
    - δ ∈ {retrieve, parametric}
    """
    CONTINUE_RETRIEVE = ("continue", "retrieve")     # 검색 후 계속
    CONTINUE_PARAMETRIC = ("continue", "parametric") # 직접 답변 후 계속  
    TERMINATE_PARAMETRIC = ("terminate", "parametric") # 직접 답변 후 종료
    
    # 주의: (terminate, retrieve)는 논문 절차상 사용되지 않음
    # terminate 선택 시 바로 최종 답변 생성으로 이동

@dataclass
class RAGAction:
    """
    논문 §2 행동 정의: a_{t+1} = (σ_{t+1}, δ_{t+1})
    """
    sigma: str  # ∈ {continue, terminate} - 종료 결정
    delta: str  # ∈ {retrieve, parametric} - 원자 결정
    
    @classmethod
    def from_action_type(cls, action_type: ActionType) -> 'RAGAction':
        """ActionType으로부터 생성"""
        sigma, delta = action_type.value
        return cls(sigma=sigma, delta=delta)
    
    @property
    def should_terminate(self) -> bool:
        """종료 여부"""
        return self.sigma == "terminate"
    
    @property
    def should_retrieve(self) -> bool:
        """검색 여부"""
        return self.delta == "retrieve"

@dataclass
class RAGState:
    """
    논문 §2 상태 정의: s_t = [x, (q_1, r_1), …, (q_t, r_t)]
    """
    x: str                    # 원 질문
    trajectory: Trajectory    # [(q_1, r_1), ..., (q_t, r_t)] as Step objects
    
    def __post_init__(self):
        """초기화 후 검증"""
        if not isinstance(self.trajectory, list):
            raise ValueError("trajectory must be a list")
    
    @property
    def current_step(self) -> int:
        """현재 스텝 번호 (0부터 시작)"""
        return len(self.trajectory)
    
    @property
    def total_retrievals(self) -> int:
        """총 retrieval 횟수 - T(s_t) 계산용"""
        return sum(1 for step in self.trajectory if step.is_retrieve)
    
    def add_step(self, step: Step) -> 'RAGState':
        """새 스텝 추가하여 새 상태 반환 (immutable)"""
        new_trajectory = self.trajectory + [step]
        return RAGState(x=self.x, trajectory=new_trajectory)
    
    def format_for_llm(self) -> str:
        """
        LLM 입력용 포맷 - 논문 §4 답변 포맷 사용
        Question: {x}
        Follow up: {q_1}
        ...
        """
        formatted = f"Question: {self.x}\n\n"
        
        for step in self.trajectory:
            formatted += f"Follow up: {step.q}\n"
            
            if step.is_retrieve:
                formatted += "Let's search the question in Wikipedia.\n"
                # Context 추가 (문서들을 요약해서)
                context = " ".join(step.docs[:2])  # 상위 2개 문서만
                formatted += f"Context: {context[:200]}...\n"
            
            formatted += f"Intermediate answer: {step.a}\n\n"
        
        return formatted.strip()
    
    @classmethod
    def initial_state(cls, question: str) -> 'RAGState':
        """초기 상태 생성: s_0 = [x]"""
        return cls(x=question, trajectory=[])