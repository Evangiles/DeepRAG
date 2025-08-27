"""
Korean-only trajectory formatting utilities
"""
from typing import List
from ...core.mdp import Step, Trajectory


class TrajectoryFormatterKO:
    @staticmethod
    def format_for_training(question: str, trajectory: Trajectory) -> str:
        formatted = f"질문: {question}\n\n"
        for i, step in enumerate(trajectory[:-1]):
            formatted += f"추가 질문: {step.q}\n"
            if step.is_retrieve:
                formatted += "문서에서 질문을 검색합니다.\n"
                if step.docs:
                    context = " ".join(step.docs[:2])[:200] + "..."
                    formatted += f"컨텍스트: {context}\n"
            formatted += f"중간 답변: {step.a}\n\n"
        final_step = trajectory[-1]
        formatted += f"최종 답변: {final_step.a}"
        return formatted


