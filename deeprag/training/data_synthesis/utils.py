"""
Data Synthesis Utilities
"""

from typing import List, Dict, Any
import logging
from ...core.mdp import Step, Trajectory
from ...configs.paper_settings import BudgetManager

logger = logging.getLogger(__name__)

class TrajectoryFormatter:
    """
    Trajectory 포맷팅 유틸리티
    DESIGN_SPEC.md §4 답변 포맷 적용
    """
    
    @staticmethod
    def format_for_training(question: str, trajectory: Trajectory) -> str:
        """
        훈련용 포맷으로 변환
        논문 §4 고정 문자열 사용
        """
        formatted = f"Question: {question}\n\n"
        
        for i, step in enumerate(trajectory[:-1]):  # 마지막 스텝 제외
            formatted += f"Follow up: {step.q}\n"
            
            if step.is_retrieve:
                formatted += "Let's search the question in Wikipedia.\n"
                if step.docs:
                    # Context 추가 (문서 요약)
                    context = " ".join(step.docs[:2])[:200] + "..."
                    formatted += f"Context: {context}\n"
            
            formatted += f"Intermediate answer: {step.a}\n\n"
        
        # 최종 답변
        final_step = trajectory[-1]
        formatted += f"So the final answer is: {final_step.a}"
        
        return formatted
    
    @staticmethod
    def format_for_display(question: str, trajectory: Trajectory, final_answer: str) -> str:
        """디스플레이용 포맷"""
        result = f"Q: {question}\n"
        result += f"Steps: {len(trajectory)}\n"
        result += f"Retrievals: {sum(1 for step in trajectory if step.is_retrieve)}\n"
        result += f"Final: {final_answer}\n"
        
        for i, step in enumerate(trajectory):
            step_type = "🔍" if step.is_retrieve else "🧠"
            result += f"  {i+1}) {step_type} {step.q[:50]}...\n"
        
        return result

class BudgetTuner:
    """
    BTS 예산 자동 조정 유틸리티
    """
    
    def __init__(self, budget_manager: BudgetManager):
        self.budget_manager = budget_manager
    
    def analyze_trajectory_lengths(self, trajectories: List[Dict]) -> Dict[str, Any]:
        """궤적 길이 분석"""
        if not trajectories:
            return {}
        
        lengths = [len(traj['trajectory']) for traj in trajectories]
        retrievals = [traj['total_retrievals'] for traj in trajectories]
        
        import numpy as np
        
        analysis = {
            'length_stats': {
                'min': min(lengths),
                'max': max(lengths),
                'mean': np.mean(lengths),
                'median': np.median(lengths),
                'p95': np.percentile(lengths, 95)
            },
            'retrieval_stats': {
                'min': min(retrievals),
                'max': max(retrievals),
                'mean': np.mean(retrievals),
                'median': np.median(retrievals),
                'p95': np.percentile(retrievals, 95)
            },
            'distribution': {
                'lengths': {str(i): lengths.count(i) for i in set(lengths)},
                'retrievals': {str(i): retrievals.count(i) for i in set(retrievals)}
            }
        }
        
        return analysis
    
    def recommend_budget(self, trajectories: List[Dict]) -> int:
        """권장 예산 계산"""
        analysis = self.analyze_trajectory_lengths(trajectories)
        if not analysis:
            return 4  # 기본값
        
        # p95 + 1을 권장 예산으로 설정
        recommended = int(analysis['length_stats']['p95']) + 1
        return max(recommended, 3)  # 최소 3으로 보장