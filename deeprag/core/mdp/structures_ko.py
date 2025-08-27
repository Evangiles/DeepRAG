"""
Korean-only state formatter for LLM prompts
"""
from typing import List
from dataclasses import dataclass
from .structures import Step, Trajectory


@dataclass
class RAGStateKO:
    x: str
    trajectory: Trajectory

    def format_for_llm(self) -> str:
        if not self.trajectory:
            return f"질문: {self.x}\n\n"
        formatted = f"질문: {self.x}\n\n"
        for step in self.trajectory:
            formatted += f"추가 질문: {step.q}\n"
            if step.is_retrieve:
                formatted += "문서에서 질문을 검색합니다.\n"
                if step.docs:
                    context = " ".join(step.docs[:2])[:200] + "..."
                    formatted += f"컨텍스트: {context}\n"
            formatted += f"중간 답변: {step.a}\n\n"
        return formatted.strip()


