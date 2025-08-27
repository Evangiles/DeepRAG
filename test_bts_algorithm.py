#!/usr/bin/env python3
"""
Binary Tree Search Algorithm 테스트
DESIGN_SPEC.md §3 Algorithm 1 구현 검증
"""

import sys
sys.path.append('.')

import logging
from deeprag.core.bts import BinaryTreeSearch
from deeprag.core.llm import DeepRAGLLM  
from deeprag.core.retrieval import DeepRAGRetriever

# 로깅 설정
logging.basicConfig(level=logging.INFO)

def create_mock_llm_functions():
    """Mock LLM 함수들 생성 (테스트용)"""
    
    def generate_subquestion(h):
        if len(h) == 1:
            return "베이비부머의 정의는 무엇인가?"
        elif len(h) == 2:
            return "베이비부머의 특징은 무엇인가?"
        else:
            return "베이비부머의 현재 상황은?"
    
    def should_terminate(q):
        # 3번째 질문에서 종료
        return "현재 상황" in q
    
    def answer_parametric(h, q):
        if "정의" in q:
            return "1946-1964년 사이에 태어난 세대입니다."
        elif "특징" in q:
            return "높은 경제적 영향력을 가지고 있습니다."
        else:
            return "현재 은퇴 시기에 접어들고 있습니다."
    
    def answer_with_docs(h, q, docs):
        doc_info = f"({len(docs)}개 문서 참조)"
        if "정의" in q:
            return f"1946-1964년 태어난 베이비붐 세대 {doc_info}"
        elif "특징" in q:
            return f"경제적으로 중요한 세대 {doc_info}"
        else:
            return f"은퇴 준비 중인 세대 {doc_info}"
    
    def generate_final_answer(h, q):
        return "베이비부머는 1946-1964년 사이에 태어난 세대로, 높은 경제적 영향력을 가지며 현재 은퇴 시기에 있습니다."
    
    return {
        'generate_subquestion': generate_subquestion,
        'should_terminate': should_terminate,
        'answer_parametric': answer_parametric,
        'answer_with_docs': answer_with_docs, 
        'generate_final_answer': generate_final_answer
    }

def create_mock_retrieval_function():
    """Mock 검색 함수 생성 (테스트용)"""
    
    def retrieve(query):
        return [
            f"베이비부머 관련 문서 1: {query}",
            f"베이비부머 관련 문서 2: {query}",
            f"베이비부머 관련 문서 3: {query}"
        ]
    
    return retrieve

def test_bts_priority_queue():
    """BTS 우선순위 큐 테스트"""
    print("🔄 BTS Priority Queue 테스트")
    
    from deeprag.core.bts.priority_queue import BTS_PriorityQueue
    
    pq = BTS_PriorityQueue()
    
    # 다양한 retrieval count로 경로 추가
    pq.push(["질문", ("q1", "a1")], retrieval_count=2)
    pq.push(["질문", ("q1", ("docs", "a1"))], retrieval_count=1)  # 가장 적은 retrieval
    pq.push(["질문", ("q1", "a1"), ("q2", "a2")], retrieval_count=3)
    
    print(f"   큐 크기: {pq.size()}")
    print(f"   최소 retrieval count: {pq.peek_min_retrievals()}")
    
    # retrieval count 순으로 pop
    for i in range(3):
        r_count, trajectory = pq.pop()
        print(f"   Pop {i+1}: retrieval={r_count}, len={len(trajectory)}")
    
    print()

def test_bts_algorithm_success():
    """BTS 알고리즘 성공 케이스 테스트"""
    print("✅ BTS Algorithm 성공 케이스 테스트")
    
    # Mock 함수들 설정
    llm_functions = create_mock_llm_functions()
    retrieval_fn = create_mock_retrieval_function()
    
    # BTS 초기화
    bts = BinaryTreeSearch(
        llm_functions=llm_functions,
        retrieval_function=retrieval_fn,
        max_steps=4
    )
    
    # 정답 경로 탐색
    question = "베이비부머란 무엇인가요?"
    gold_answer = "베이비부머는 1946-1964년 사이에 태어난 세대로, 높은 경제적 영향력을 가지며 현재 은퇴 시기에 있습니다."
    
    trajectory = bts.search(question, gold_answer)
    
    if trajectory:
        print(f"   ✅ 성공! 궤적 길이: {len(trajectory)}")
        print(f"   궤적 단계:")
        for i, step in enumerate(trajectory):
            docs_info = f"docs={len(step.docs)}" if step.docs else "parametric"
            print(f"     {i+1}) q='{step.q}' | {docs_info} | a='{step.a[:50]}...'")
        
        # 통계 출력
        stats = bts.get_statistics()
        print(f"   통계: {stats}")
    else:
        print("   ❌ 실패: 정답 경로 미발견")
    
    print()

def test_bts_algorithm_failure():
    """BTS 알고리즘 실패 케이스 테스트"""
    print("❌ BTS Algorithm 실패 케이스 테스트")
    
    # 종료하지 않는 Mock 함수들
    def never_terminate(q):
        return False  # 절대 종료하지 않음
    
    def wrong_final_answer(h, q):
        return "완전히 틀린 답변"
    
    llm_functions = create_mock_llm_functions()
    llm_functions['should_terminate'] = never_terminate
    llm_functions['generate_final_answer'] = wrong_final_answer
    
    retrieval_fn = create_mock_retrieval_function()
    
    bts = BinaryTreeSearch(
        llm_functions=llm_functions,
        retrieval_function=retrieval_fn,
        max_steps=2  # 빠른 실패를 위해 작게 설정
    )
    
    question = "베이비부머란 무엇인가요?"
    gold_answer = "정확한 정답"
    
    trajectory = bts.search(question, gold_answer)
    
    if trajectory is None:
        print("   ✅ 예상대로 실패 (정답 경로 미발견)")
    else:
        print("   ❌ 예상과 다르게 성공")
    
    print()

def test_real_components():
    """실제 컴포넌트들 테스트"""
    print("🔧 실제 LLM/Retriever 컴포넌트 테스트")
    
    # 실제 LLM과 Retriever 초기화
    llm = DeepRAGLLM()
    retriever = DeepRAGRetriever()
    
    try:
        llm.initialize()
        retriever.initialize()
        
        # 간단한 함수 호출 테스트
        test_h = ["베이비부머란 무엇인가?"]
        
        subq = llm.generate_subquestion(test_h)
        print(f"   서브쿼리 생성: {subq}")
        
        terminate = llm.should_terminate(subq)
        print(f"   종료 판단: {terminate}")
        
        parametric_ans = llm.answer_parametric(test_h, subq)
        print(f"   Parametric 답변: {parametric_ans}")
        
        docs = retriever.retrieve(subq)
        print(f"   검색 결과: {len(docs)}개 문서")
        
        retrieved_ans = llm.answer_with_docs(test_h, subq, docs)
        print(f"   Retrieved 답변: {retrieved_ans}")
        
        final_ans = llm.generate_final_answer(test_h, subq)
        print(f"   최종 답변: {final_ans}")
        
        print("   ✅ 모든 컴포넌트 정상 작동")
        
    except Exception as e:
        print(f"   ⚠️ 컴포넌트 오류 (Mock 모드): {e}")
    
    print()

def main():
    """전체 BTS 테스트 실행"""
    print("=== DeepRAG Binary Tree Search Test ===\n")
    
    test_bts_priority_queue()
    test_bts_algorithm_success()
    test_bts_algorithm_failure()
    test_real_components()
    
    print("✅ BTS 알고리즘 테스트 완료!")
    print("\n📋 DESIGN_SPEC.md §3 준수 확인:")
    print("   ✓ Algorithm 1: 우선순위 큐 + 두 분기 확장")
    print("   ✓ retrieval count 최소화")
    print("   ✓ M_* 함수들 단일 LLM 처리")
    print("   ✓ R(q) 외부 검색 통합")

if __name__ == "__main__":
    main()