"""
최소한의 DeepRAG 로깅 시스템
- LLM 입력/출력 완전 투명 기록
- BTS 분기점 명확 표시  
- 진행상황 완벽 파악 가능
"""

import time
from typing import Optional, Dict, Any, List

class SimpleLogger:
    """최소한의 로깅 시스템"""
    
    def __init__(self):
        self.enabled = True
        self.current_request = None
        
    def start_request(self, question: str):
        """요청 시작"""
        if not self.enabled:
            return
            
        self.current_request = {
            'question': question,
            'start_time': time.time(),
            'steps': []
        }
        
        print(f"\n{'='*80}")
        print(f"[REQUEST START] {question}")
        print(f"{'='*80}")
    
    def log_llm_call(self, function_name: str, input_data: str, output: str, step_info: Optional[str] = None):
        """LLM 호출 완전 기록"""
        if not self.enabled:
            return
            
        print(f"\n[LLM CALL] {function_name}")
        if step_info:
            print(f"[STEP INFO] {step_info}")
        print(f"[INPUT]\n{input_data}")
        print(f"[OUTPUT]\n{output}")
        print(f"{'-'*80}")
        
        if self.current_request:
            self.current_request['steps'].append({
                'type': 'llm_call',
                'function': function_name,
                'input': input_data,
                'output': output,
                'step_info': step_info,
                'timestamp': time.time()
            })
    
    def log_retrieval(self, query: str, documents: List[str], step_info: Optional[str] = None):
        """검색 결과 완전 기록"""
        if not self.enabled:
            return
            
        print(f"\n[RETRIEVAL]")
        if step_info:
            print(f"[STEP INFO] {step_info}")
        print(f"[QUERY] {query}")
        print(f"[DOCUMENTS]")
        for i, doc in enumerate(documents, 1):
            print(f"  Doc {i}: {doc}")
        print(f"{'-'*80}")
        
        if self.current_request:
            self.current_request['steps'].append({
                'type': 'retrieval',
                'query': query,
                'documents': documents,
                'step_info': step_info,
                'timestamp': time.time()
            })
    
    def log_bts_branch(self, branch_type: str, path_info: str, retrieval_count: int):
        """BTS 분기점 기록"""
        if not self.enabled:
            return
            
        print(f"\n[BTS BRANCH] {branch_type}")
        print(f"[PATH] {path_info}")
        print(f"[RETRIEVAL COUNT] {retrieval_count}")
        print(f"{'-'*80}")
        
        if self.current_request:
            self.current_request['steps'].append({
                'type': 'bts_branch',
                'branch_type': branch_type,
                'path_info': path_info,
                'retrieval_count': retrieval_count,
                'timestamp': time.time()
            })
    
    def log_bts_result(self, success: bool, final_answer: Optional[str] = None, reason: Optional[str] = None):
        """BTS 결과 기록"""
        if not self.enabled:
            return
            
        status = "SUCCESS" if success else "FAILED"
        print(f"\n[BTS RESULT] {status}")
        if final_answer:
            print(f"[FINAL ANSWER] {final_answer}")
        if reason:
            print(f"[REASON] {reason}")
        print(f"{'-'*80}")
        
        if self.current_request:
            self.current_request['steps'].append({
                'type': 'bts_result',
                'success': success,
                'final_answer': final_answer,
                'reason': reason,
                'timestamp': time.time()
            })
    
    def end_request(self):
        """요청 종료"""
        if not self.enabled or not self.current_request:
            return
            
        duration = time.time() - self.current_request['start_time']
        print(f"\n[REQUEST END] Duration: {duration:.2f}s")
        print(f"{'='*80}\n")
        
        self.current_request = None
    
    def set_enabled(self, enabled: bool):
        """로깅 활성화/비활성화"""
        self.enabled = enabled

# 전역 인스턴스
logger = SimpleLogger()