# DeepRAG BTS 로깅 흐름 분석 및 문제점

## 현재 로깅 구조 개요

### 1. 로깅 계층별 출력 현황

#### A. `context_splitter.py` - GoldContextRetriever
```
INFO - [CONTEXT] ===== QA 초기화 =====
INFO - [CONTEXT] 질문: '베이비 부머 가운데...'  
INFO - [CONTEXT] 정답: '38.3%'
INFO - [CONTEXT] 원본 컨텍스트 길이: XXXX자
INFO - [CONTEXT] 원본 컨텍스트: [전체 텍스트]  # 매우 길음
INFO - [CONTEXT] 분할된 청크 수: 3
INFO - [CONTEXT] 청크 3 (전체): [전체 텍스트]  # 3번째만 출력
```

#### B. `bts/algorithm.py` - BTS 탐색 과정
```
INFO - [BTS FLOW] ===== 새 질문 시작 =====
INFO - [BTS FLOW] 원본 질문: '...'
INFO - [BTS FLOW] 정답: '38.3%'
INFO - [BTS STEP] === 스텝 X 시작 ===
INFO - [BTS STEP] 현재 경로 길이: Y, 사용된 검색 수: Z
INFO - [BTS BRANCH] === Parametric 분기 ===
INFO - [BTS BRANCH] === Retrieve 분기 ===  
INFO - [BTS FINAL] === 최종 답변 생성 단계 ===
INFO - [JUDGE] ===== 정답 판정 시작 =====
```

#### C. `llm/model.py` - LLM 함수별 출력
```
INFO - [TERMINATE] 종료 판단 결과: False
INFO - [PARAMETRIC] 생성된 답변: '...'
INFO - [RETRIEVE] ===== LLM 입력 프롬프트 =====  # Doc3 조건시만
INFO - [RETRIEVE] 생성된 답변: '...'
INFO - [FINAL] ===== LLM 입력 프롬프트 =====  # 항상
INFO - [FINAL] 최종 답변: '...'
```

#### D. `synthesizer.py` - 배치 처리 진행상황
```
INFO - vLLM 배치 궤적 생성 완료!
INFO - 성공률: 100.0% (1/1)
INFO - === 생성 결과 분석 ===
INFO - 검색 횟수 분포: 1회: 1개
```

## 주요 문제점 식별

### 1. **로깅 조건 불일치**
```python
# context_splitter.py - 3번째만 출력한다고 했는데
if step_number == 3:
    logger.info(f"[CONTEXT] === Step {step_number} 컨텍스트 제공 (경로별) ===")

# model.py - Doc3 조건이 제대로 작동하지 않음
if "검색된 문서 3" in prompt:
    logger.info(f"[{function_name}] ===== LLM 입력 프롬프트 =====")
elif function_name == "FINAL":  # 이 조건 때문에 항상 출력
    logger.info(f"[{function_name}] ===== LLM 입력 프롬프트 =====")
```

### 2. **BTS 병렬 탐색으로 인한 혼재**

**실제 BTS 동작:**
```
PQ에서 여러 경로를 병렬 탐색:
- (r=0, h=[원본, parametric1])  
- (r=0, h=[원본, parametric2])
- (r=1, h=[원본, retrieve1]) 
```

**로깅에서 보이는 것:**
```
[PARAMETRIC] 생성된 답변: '45세에서 54세...'  # 1번째 분기
[RETRIEVE] 생성된 답변: '문서에서 찾을 수 없음'    # 2번째 분기  
[PARAMETRIC] 생성된 답변: '45세에서 54세...'  # 3번째 분기
[RETRIEVE] 생성된 답변: '38.3%라는 통계...'   # 4번째 분기 (성공)
```

사용자에게는 "같은 답변이 반복되고 있다"로 보임.

### 3. **최종 통계와 로깅의 괴리**

**통계 출력:**
```
검색 횟수 분포: 1회: 1개  # 최종 성공 경로의 retrieval 횟수
평균 검색 횟수: 1.0
```

**로깅에서 본 것:**
```
[CONTEXT] 청크 3 (전체): ...  # GoldContextRetriever가 3번째 호출됨
[RETRIEVE] 검색된 문서 3: ...  # "검색된 문서 3"이 보임
```

**혼란 포인트:** "검색을 1번만 했는데 왜 컨텍스트 3이 나와?"

### 4. **로깅 시점과 실제 실행의 불일치**

```python
# retrieve_next_chunk에서 step_number 계산
retrieve_count = 0  # 경로에서 이미 수행된 retrieve 횟수 계산
step_number = retrieve_count + 1  # 이번 호출이 N번째

# 하지만 BTS는 여러 분기를 탐색하므로
# 실제로는 여러 번의 retrieve_next_chunk 호출이 발생
```

## 로깅 개선 방향

### 1. **로깅 레벨 조정**
```python
# DEBUG로 강등할 것들
- BTS 탐색 세부사항 ([BTS STEP], [BTS BRANCH])
- LLM 중간 결과 ([PARAMETRIC], [RETRIEVE])  
- 컨텍스트 분할 세부사항

# INFO로 유지할 것들  
- QA 초기화 (요약만)
- 최종 성공 경로 요약
- 성능 통계
```

### 2. **조건부 로깅 통일**
```python
# 모든 계층에서 동일한 조건 사용
should_log = (최종_성공_경로 and step_number == 3) or function_name == "FINAL"
```

### 3. **BTS 경로별 로깅 분리**
```python
# 각 분기에 고유 ID 부여
branch_id = f"{r_used}_{len(h)}"  
logger.debug(f"[BTS-{branch_id}] Parametric: {result}")
```

### 4. **통계와 로깅의 일관성**
```python
# 최종 성공 경로만 상세 로깅
if is_success_path:
    logger.info(f"[SUCCESS] 경로: {trajectory_summary}")
    logger.info(f"[SUCCESS] 검색 횟수: {actual_retrieve_count}")
```

## 현재 로깅이 혼란스러운 이유 요약

1. **여러 분기의 로그가 섞임** - BTS 병렬 탐색 특성
2. **조건부 로깅 실패** - "Doc3만 출력"이 제대로 작동하지 않음  
3. **과도한 INFO 레벨** - 디버깅 정보가 메인 출력과 섞임
4. **통계 불일치** - 최종 경로 통계 vs 전체 탐색 로그
5. **시점 혼재** - 여러 시점의 상태가 동시 출력

**결론:** 로깅 조건 통일과 레벨 조정만으로도 출력 가독성이 크게 개선될 것.