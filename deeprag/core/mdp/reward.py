"""
MDP 보상 함수 - DESIGN_SPEC.md §2 보상 정의 그대로
"""

from .structures import RAGState
from ...configs.paper_settings import AnswerValidator, DEFAULT_SETTINGS

class RewardFunction:
    """
    논문 §2 보상 정의: R = -C(o) × T(s_t)
    - C(o) = 1 (정답), ∞ (오답)  
    - T(s_t): 총 retrieval 비용(횟수)
    - 데이터 합성 시 경로 선정 기준으로만 사용
    """
    
    def __init__(self):
        self.answer_validator = AnswerValidator()
    
    def compute_reward(
        self, 
        final_answer: str, 
        gold_answer: str, 
        final_state: RAGState
    ) -> float:
        """
        최종 시점 보상 계산
        
        Args:
            final_answer: 모델이 생성한 최종 답변
            gold_answer: 정답
            final_state: 최종 상태 (retrieval 횟수 계산용)
            
        Returns:
            보상값: -C(o) × T(s_t)
        """
        # C(o) 계산: 정답 여부
        is_correct = self.answer_validator.is_equal(final_answer, gold_answer)
        C_o = 1 if is_correct else float('inf')
        
        # T(s_t) 계산: 총 retrieval 비용
        T_st = final_state.total_retrievals
        
        # R = -C(o) × T(s_t)
        if is_correct:
            reward = -1 * T_st  # 정답이면 -retrieval_count
        else:
            reward = -float('inf')  # 오답이면 -∞
        
        return reward
    
    def is_optimal_trajectory(
        self,
        final_answer: str,
        gold_answer: str, 
        final_state: RAGState,
        competing_trajectories: list = None
    ) -> bool:
        """
        최적 궤적 판정 (BTS에서 사용)
        
        Args:
            final_answer: 최종 답변
            gold_answer: 정답
            final_state: 최종 상태
            competing_trajectories: 경쟁하는 다른 궤적들 (선택사항)
            
        Returns:
            최적 궤적 여부
        """
        # 1. 정답이어야 함
        if not self.answer_validator.is_equal(final_answer, gold_answer):
            return False
        
        # 2. 경쟁 궤적이 있다면 retrieval 횟수로 비교
        if competing_trajectories:
            current_retrievals = final_state.total_retrievals
            for other_trajectory in competing_trajectories:
                if other_trajectory['retrievals'] < current_retrievals:
                    return False
        
        return True
    
    def compare_trajectories(
        self,
        traj1: dict,  # {'final_answer': str, 'state': RAGState}
        traj2: dict,  # {'final_answer': str, 'state': RAGState}
        gold_answer: str
    ) -> int:
        """
        두 궤적 비교 (BTS 우선순위 큐용)
        
        Returns:
            -1: traj1이 더 좋음
             0: 동일
             1: traj2가 더 좋음
        """
        reward1 = self.compute_reward(traj1['final_answer'], gold_answer, traj1['state'])
        reward2 = self.compute_reward(traj2['final_answer'], gold_answer, traj2['state'])
        
        # 보상이 높을수록 좋음 (retrieval이 적을수록 좋음)
        if reward1 > reward2:
            return -1
        elif reward1 < reward2:
            return 1
        else:
            return 0