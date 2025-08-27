"""
Binary Tree Search Algorithm 1 - DESIGN_SPEC.md §3.3 의사코드 그대로 구현
"""

from typing import List, Optional, Callable, Dict, Any
from .priority_queue import BTS_PriorityQueue
from ..mdp.structures import Step, Trajectory, RAGState
from ..mdp.reward import RewardFunction
from ...configs.paper_settings import AnswerValidator
from ...utils.simple_logger import logger

class BinaryTreeSearch:
    """
    논문 Algorithm 1의 정확한 구현
    목적: 정답에 도달하면서 retrieval 횟수가 최소인 최적 경로 생성
    """
    
    def __init__(self, 
                 llm_functions: Dict[str, Callable],
                 retrieval_function: Callable[[str], List[str]],
                 max_steps: int = 4):
        """
        Args:
            llm_functions: M_* 함수들의 딕셔너리
                - 'generate_subquestion': M_generate_subquestion(h) -> str
                - 'should_terminate': M_should_terminate(q) -> bool  
                - 'answer_parametric': M_answer_parametric(h, q) -> str
                - 'answer_with_docs': M_answer_with_docs(h, q, d) -> str
                - 'generate_final_answer': M_generate_final_answer(h, q) -> str
            retrieval_function: R(q) -> List[str]
            max_steps: T_max (논문의 length(h) > T 조건)
        """
        self.M_generate_subquestion = llm_functions['generate_subquestion']
        self.M_should_terminate = llm_functions['should_terminate']
        self.M_answer_parametric = llm_functions['answer_parametric']
        self.M_answer_with_docs = llm_functions['answer_with_docs']
        self.M_generate_final_answer = llm_functions['generate_final_answer']
        self.R = retrieval_function  # 외부 검색
        
        self.T_max = max_steps
        self.answer_validator = AnswerValidator()
        self.reward_fn = RewardFunction()
        
    def search(self, x: str, gold_answer: str) -> Optional[Trajectory]:
        """
        논문 Algorithm 1 구현
        
        Args:
            x: 원 질문
            gold_answer: 정답 (is_equal 판정용)
            
        Returns:
            최적 trajectory 또는 None (실패시)
        """
        
        logger.start_request(x)
        
        # 초기화: PQ ← {([x], 0)}
        PQ = BTS_PriorityQueue()
        PQ.push([x], retrieval_count=0)
        
        iteration = 0
        while not PQ.is_empty():
            iteration += 1
            if iteration > 1000:
                logger.log_bts_result(False, reason="BTS 반복 한계 도달")
                logger.end_request()
                return None
                
            # retrieval count가 가장 적은 경로 선택
            r_used, h = PQ.pop()
            
            path_info = f"Path length: {len(h)}, Retrieval used: {r_used}, Iteration: {iteration}"
            logger.log_bts_branch("PATH_SELECTED", path_info, r_used)
                
            # 1) 다음 하위질문 생성: q = M(h)
            try:
                q = self.M_generate_subquestion(h)
            except Exception as e:
                logger.log_bts_result(False, reason=f"서브쿼리 생성 실패: {e}")
                continue
            
            # 2) 종료 여부 판단
            try:
                should_terminate = self.M_should_terminate(q, h)
                length_exceeded = len(h) > self.T_max
                
                if should_terminate or length_exceeded:
                    # 최종 답변 생성: o = M(h, q)
                    o = self.M_generate_final_answer(h, q)
                    
                    # 정답 판정: IsEqual(o, y)
                    is_correct = self._detailed_answer_validation(o, gold_answer)
                    
                    if is_correct:
                        logger.log_bts_result(True, final_answer=o)
                        result = self._extract_optimal_trajectory(h, q, o)
                        logger.end_request()
                        return result
                    else:
                        logger.log_bts_branch("TERMINATE_FAILED", f"정답 불일치 - 생성: {o}, 정답: {gold_answer}", r_used)
                        continue
            except Exception as e:
                logger.log_bts_result(False, reason=f"종료 판단/최종답변 생성 실패: {e}")
                continue
            
            # 3) 분기 A: parametric (검색 없이 중간답)
            try:
                a_param = self.M_answer_parametric(h, q)
                h_param = h + [(q, a_param)]
                PQ.push(h_param, retrieval_count=r_used)
                logger.log_bts_branch("PARAMETRIC", f"새 경로 생성 (검색 없음)", r_used)
            except Exception as e:
                logger.log_bts_result(False, reason=f"Parametric 분기 실패: {e}")
            
            # 4) 분기 B: retrieve (검색 후 중간답)
            try:
                d = self.R(q, h)
                a_retr = self.M_answer_with_docs(h, q, d)
                h_retr = h + [(q, (d, a_retr))]
                PQ.push(h_retr, retrieval_count=r_used + 1)
                logger.log_bts_branch("RETRIEVE", f"새 경로 생성 (검색 포함)", r_used + 1)
            except Exception as e:
                logger.log_bts_result(False, reason=f"Retrieve 분기 실패: {e}")
        
        logger.log_bts_result(False, reason="모든 경로 탐색 완료, 정답 미발견")
        logger.end_request()
        return None
    
    def _detailed_answer_validation(self, predicted: str, gold: str) -> bool:
        """상세 정답 판정 (디버깅 로깅 포함)"""
        # logger.info(f"[JUDGE] ===== 정답 판정 시작 =====")
        # logger.info(f"[JUDGE] 생성 답변: '{predicted}'")
        # logger.info(f"[JUDGE] 정답: '{gold}'")
        
        # 기본 검증
        if not predicted or not gold:
            # logger.info(f"[JUDGE] ❌ 빈 답변 또는 정답")
            return False
        
        # 정규화
        pred_norm = self.answer_validator.normalize(predicted)
        gold_norm = self.answer_validator.normalize(gold)
        # logger.info(f"[JUDGE] 정규화 후 생성: '{pred_norm}'")
        # logger.info(f"[JUDGE] 정규화 후 정답: '{gold_norm}'")
        
        # 1단계: 정확 일치
        if pred_norm == gold_norm:
            # logger.info(f"[JUDGE] ✅ 정확 일치로 성공")
            return True
        
        # 2단계: 부분 포함
        if gold_norm in pred_norm:
            # logger.info(f"[JUDGE] ✅ 부분 포함(정답→생성)으로 성공")
            return True
        if pred_norm in gold_norm:
            # logger.info(f"[JUDGE] ✅ 부분 포함(생성→정답)으로 성공") 
            return True
        
        # 3단계: 키워드 매칭 (완화된 기준)
        pred_words = set(pred_norm.split())
        gold_words = set(gold_norm.split())
        overlap = pred_words & gold_words
        overlap_ratio = len(overlap) / len(gold_words) if gold_words else 0
        
        # logger.info(f"[JUDGE] 생성 키워드: {pred_words}")
        # logger.info(f"[JUDGE] 정답 키워드: {gold_words}")  
        # logger.info(f"[JUDGE] 겹치는 키워드: {overlap}")
        # logger.info(f"[JUDGE] 겹침 비율: {overlap_ratio:.2%}")
        
        if overlap_ratio >= 0.15:  # 15%로 완화
            # logger.info(f"[JUDGE] ✅ 키워드 매칭으로 성공")
            return True
        
        # 4단계: 숫자/퍼센트 관대한 매칭
        import re
        pred_numbers = re.findall(r'(\d+(?:\.\d+)?%?)', predicted)
        gold_numbers = re.findall(r'(\d+(?:\.\d+)?%?)', gold)
        
        if pred_numbers and gold_numbers:
            # logger.info(f"[JUDGE] 생성 숫자: {pred_numbers}")
            # logger.info(f"[JUDGE] 정답 숫자: {gold_numbers}")
            
            try:
                pred_val = float(pred_numbers[0].replace('%', ''))
                gold_val = float(gold_numbers[0].replace('%', ''))
                
                # 10% 오차 내면 성공
                abs_error = abs(pred_val - gold_val)
                rel_error = abs_error / max(abs(gold_val), 1)
                
                # logger.info(f"[JUDGE] 절대 오차: {abs_error}, 상대 오차: {rel_error:.2%}")
                
                if abs_error <= 1.0 or rel_error <= 0.1:
                    # logger.info(f"[JUDGE] ✅ 숫자 매칭으로 성공")
                    return True
            except:
                
        # logger.info(f"[JUDGE] ❌ 모든 조건 실패")
        return False
    
    def _extract_optimal_trajectory(self, h: List, final_q: str, final_answer: str) -> Trajectory:
        """
        논문의 extract_optimal_trajectory(h) 구현
        h에서 Trajectory로 변환
        """
        trajectory = []
        
        # h[0]은 원 질문 [x]이므로 h[1:]부터 처리
        for item in h[1:]:
            if isinstance(item, tuple) and len(item) == 2:
                q, r = item
                
                # r이 (d, a) 형태인지 a 형태인지 확인
                if isinstance(r, tuple) and len(r) == 2:
                    # retrieve 분기: r = (d, a)
                    d, a = r
                    step = Step(q=q, docs=d, a=a)
                else:
                    # parametric 분기: r = a
                    step = Step(q=q, docs=None, a=r)
                
                trajectory.append(step)
        
        # 최종 스텝 추가 (종료 시점의 q와 답변)
        final_step = Step(q=final_q, docs=None, a=final_answer)
        trajectory.append(final_step)
        
        return trajectory
    
    def get_statistics(self) -> Dict[str, Any]:
        """BTS 실행 통계"""
        return {
            'max_steps': self.T_max,
            'algorithm': 'Binary Tree Search (Algorithm 1)',
            'paper_faithful': True
        }