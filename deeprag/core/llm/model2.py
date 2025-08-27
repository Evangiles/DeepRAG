"""
Multiple‑Choice specialized LLM wrapper (4‑choice)

- Extends DeepRAGLLM to work better with 4‑option MC questions
- Automatically extracts options from the formatted trajectory/question text
- Guides the model to pick ONE of the provided options
- Post‑processes the model output to return exactly the chosen option text

Usage: Swap DeepRAGLLM with DeepRAGLLM_MC in the pipeline when using 4‑choice data.
"""

from __future__ import annotations

from typing import List, Tuple
import logging
import re

from .model import DeepRAGLLM


logger = logging.getLogger(__name__)


class DeepRAGLLM_MC(DeepRAGLLM):
    """
    Multiple‑choice aware LLM wrapper.

    Notes
    - No interface changes for BTS: keeps the same M_* signatures
    - Options are extracted from the question text if present (e.g., a block headed by '선택지:')
    - Final answer is constrained to be exactly one option's text when options are detected
    """

    # ---------- Helpers ----------
    @staticmethod
    def _extract_options_from_text(text: str) -> List[str]:
        """
        Parse options embedded in the question/trajectory text.

        Supported patterns (Korean MC formatting expected):
        - A header line '선택지:' followed by one option per line
          e.g., '(A) 38.3%\n(B) 22.9%\n(C) 7.7%\n(D) 93.1%'
        - Lines starting with '(A)', '(B)', '(C)', '(D)' or their lowercase variants

        Returns:
            list of option texts with labels removed and whitespace trimmed
        """
        if not text:
            return []

        options: List[str] = []

        # Try to locate a '선택지:' block first
        block_match = re.search(r"선택지:([\s\S]+)$", text, re.MULTILINE)
        if block_match:
            block = block_match.group(1)
        else:
            # If no explicit header, use the whole text as a fallback search area
            block = text

        # Match lines like '(A) ...' '(B) ...'
        for line in block.splitlines():
            line_stripped = line.strip()
            m = re.match(r"^\(([A-Da-d])\)\s*(.+)$", line_stripped)
            if m:
                opt_text = m.group(2).strip()
                if opt_text:
                    options.append(opt_text)

        # If still empty, try bullet-like patterns (less strict)
        if not options:
            alt = re.findall(r"\(([A-Da-d])\)\s*([^\n]+)", block)
            for _, opt_text in alt:
                opt_text = opt_text.strip()
                if opt_text:
                    options.append(opt_text)

        # Deduplicate while preserving order
        seen = set()
        deduped: List[str] = []
        for o in options:
            if o not in seen:
                seen.add(o)
                deduped.append(o)

        return deduped

    @staticmethod
    def _append_choice_guidance(prompt: str, options: List[str]) -> str:
        if not options:
            return prompt
        # Guide the model to output the exact option text only
        guide_lines = [
            "",
            "다음은 선택지입니다. 반드시 이 중 한 개의 '텍스트만' 그대로 출력하세요.",
        ]
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, o in enumerate(options):
            if i >= 26:
                break
            guide_lines.append(f"({labels[i]}) {o}")
        guide_lines.append("추가 설명, 라벨, 번역, 부가 문장 없이 '정답의 텍스트만' 출력하세요.")
        return prompt + "\n" + "\n".join(guide_lines)

    @staticmethod
    def _postprocess_to_single_choice(response: str, options: List[str]) -> str:
        """
        If any option text appears in the response, return exactly that text.
        Otherwise, return the original response.
        """
        if not response or not options:
            return response

        # Exact text containment priority
        for opt in options:
            if opt and opt in response:
                return opt

        # If percentages are used, try to normalize basic number-with-% forms
        # and map if one unique match exists
        pct_in_resp = re.findall(r"\d+(?:[\.,]\d+)?%", response)
        if len(pct_in_resp) == 1:
            candidate = pct_in_resp[0].replace(",", "")
            for opt in options:
                if candidate in opt.replace(",", ""):
                    return opt

        return response

    # ---------- M_* overrides (only where MC guidance helps) ----------
    def answer_with_docs(self, h: List, q: str, docs: List[str]) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            return f"[Retrieved] {q}에 대한 답변입니다."

        context = self._format_trajectory_for_prompt(h)
        options = self._extract_options_from_text(context)

        # Build prompt with retrieved docs (same as base) + MC guidance
        doc_context = "\n".join(docs) if docs else ""
        prompt = f"""{context}

Follow up: {q}
Let's search the question in Wikipedia.

Retrieved Context:
{doc_context}

Based on the above context, answer strictly using the provided information.
"""
        prompt = self._append_choice_guidance(prompt, options)
        prompt += "\nIntermediate answer:"

        response = self._generate_text(prompt, max_tokens=150, function_name="RETRIEVE")
        response = self._postprocess_to_single_choice(response, options)
        return response

    def generate_final_answer(self, h: List, q: str) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            return "최종 답변입니다."

        context = self._format_trajectory_for_prompt(h)
        options = self._extract_options_from_text(context)

        prompt = f"""{context}

Follow up: {q}

위 정보를 종합하여 최종 답변을 제시하세요. 반드시 한국어로 답변하세요.
"""
        prompt = self._append_choice_guidance(prompt, options)
        prompt += "\nSo the final answer is:"

        response = self._generate_text(prompt, max_tokens=200, function_name="FINAL")
        response = self._postprocess_to_single_choice(response, options)
        return response


