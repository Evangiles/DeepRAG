"""
Korean-only DeepRAG LLM wrapper

- 모든 프롬프트/라벨/중단토큰을 한국어로 통일
- 원본 DeepRAGLLM과 동일한 인터페이스 유지
"""

from typing import List, Optional
from .model import DeepRAGLLM


class DeepRAGLLM_KO(DeepRAGLLM):
    def generate_subquestion(self, h: List) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            return "다음으로 알아봐야 할 핵심 키워드는?"

        context = self._format_trajectory_for_prompt(h)
        prompt = f"""{context}

다음 추론 스텝을 위한 검색 친화적 "원자 서브쿼리" 1개를 만드세요.

규칙:
- 반드시 한 줄만 출력: "추가 질문: ..." (그 외 텍스트 금지)
- 의문형/경어/추가 설명 금지. 마침표/물음표 없이 핵심 키워드만.
- 질문에 연/월/일/버전/단위(%, 억원 등)가 있으면 반드시 포함.

추가 질문:"""
        response = self._generate_text(prompt, max_tokens=24, function_name="SUBQUERY")
        if "추가 질문:" in response:
            return response.split("추가 질문:", 1)[-1].strip()
        return response.strip()

    def answer_parametric(self, h: List, q: str) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            return f"[내부지식] {q}에 대한 답변입니다."
        context = self._format_trajectory_for_prompt(h)
        prompt = f"""{context}

추가 질문: {q}

추가 자료 없이 기존 대화 맥락과 내부 지식만으로 한국어로 간결히 답하세요.

중간 답변:"""
        return self._generate_text(prompt, max_tokens=256, function_name="PARAMETRIC")

    def answer_with_docs(self, h: List, q: str, docs: List[str]) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            return f"[문서기반] {q}에 대한 답변입니다."
        doc_context = "\n".join(docs) if docs else ""
        context = self._format_trajectory_for_prompt(h)
        prompt = f"""{context}

추가 질문: {q}
문서에서 질문을 검색합니다.

검색된 컨텍스트:
{doc_context}

**규칙**: 위 문서의 사실만 사용하여 한국어로 간결히 답하세요. 문서에 답이 없으면 "문서에서 찾을 수 없습니다"라고 답하세요.

중간 답변:"""
        return self._generate_text(prompt, max_tokens=256, function_name="RETRIEVE")

    def generate_final_answer(self, h: List, q: str) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            return "최종 답변입니다."
        context = self._format_trajectory_for_prompt(h)
        prompt = f"""{context}

추가 질문: {q}

위의 정보를 종합하여 한국어로 최종 답을 한 문장으로 제시하세요.

최종 답변:"""
        return self._generate_text(prompt, max_tokens=512, function_name="FINAL")

    def _format_trajectory_for_prompt(self, h: List) -> str:
        if len(h) <= 1:
            return f"질문: {h[0]}\n\n"
        formatted = f"질문: {h[0]}\n\n"
        for item in h[1:]:
            if isinstance(item, tuple) and len(item) == 2:
                q, r = item
                formatted += f"추가 질문: {q}\n"
                if isinstance(r, tuple) and len(r) == 2:
                    d, a = r
                    formatted += "문서에서 질문을 검색합니다.\n"
                    formatted += f"컨텍스트: {' '.join(d[:2])[:100]}...\n"
                    formatted += f"중간 답변: {a}\n\n"
                else:
                    formatted += f"중간 답변: {r}\n\n"
        return formatted.strip()


