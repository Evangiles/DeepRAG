# DeepRAG Paper‑Faithful Implementation Design

> 본 문서는 **“DeepRAG: Thinking to Retrieve Step by Step for Large Language Models (arXiv:2502.01142)”** 에 **실제로 명시된 내용만**을 근거로 재현 가능한 설계를 제시합니다. 논문 외 요소(규칙 기반 플래너/저지, 휴리스틱 confidence, 리랭커, 도메인별 규칙, 임의 하이퍼파라미터/지표)는 **도입하지 않습니다**. 논문에 구체치가 없는 항목은 **미정(unspecified)** 으로 표기합니다.

---

## 1) 범위와 원칙
- **사용 용어/기호**: 논문 표기와 동일(예: *retrieval narrative, atomic decisions, MDP (S,A,P,R), Binary Tree Search, Imitation Learning, Chain of Calibration*).
- **출력 포맷**: 논문 부록의 **고정 문자열**을 그대로 사용 (아래 §4 참조).
- **평가 섹션**: 요구에 따라 포함하지 않음(“엔드투엔드 검증”만 언급 가능).

**Paper‑Faithfulness Checklist**
- [x] 별도 규칙 기반 Planner/Judge 없음
- [x] 휴리스틱 confidence/threshold 없음
- [x] 외부 reranker/도메인 규칙 없음
- [x] IL 마스킹/CoC 목적식만 사용

---

## 2) MDP 정의(논문 표기 그대로)
- **상태** \( s_t = [x, (q_1, r_1), …, (q_t, r_t)] \)
  - \(x\): 원 질문
  - \(q_i\): i번째 하위질문 (*Follow up: …*)
  - \(r_i\): i번째 중간 결과
    - *parametric* 분기: \(r_i = a_i\) (외부 검색 없이 생성한 중간답)
    - *retrieve* 분기: \(r_i = (d_i, a_i)\) (검색 문서 \(d_i\)와 그 기반 중간답)
- **행동** \( a_{t+1} = (\sigma_{t+1}, \delta_{t+1}) \)
  - 종료 결정: \( \sigma_{t+1} \in \{\texttt{continue}, \texttt{terminate}\} \)
  - 원자 결정: \( \delta_{t+1} \in \{\texttt{retrieve}, \texttt{parametric}\} \)
  - **주의**: \(\sigma=\texttt{terminate}\)인 경우 해당 스텝에서 추가 검색은 수행되지 않음.
- **전이**
  - *parametric*: 문서 없이 \(a_{t+1}\) 생성 → \( s_{t+1} = s_t + [(q_{t+1}, a_{t+1})] \)
  - *retrieve*: \(d_{t+1} = R(q_{t+1})\) 검색 후 \(a_{t+1}\) 생성 → \( s_{t+1} = s_t + [(q_{t+1}, (d_{t+1}, a_{t+1}))] \)
  - *terminate*: 최종답 \(o\) 생성 후 종료
- **보상**(데이터 합성 시 경로 선정 기준으로만 사용)
  - 최종 시점에만 \( R = - C(o) \times T(s_t) \)
  - \( C(o)=1 \) (정답), \( C(o)=\infty \) (오답) / \( T(s_t) \): 총 retrieval 비용(횟수)

---

## 3) Binary Tree Search (데이터 합성; 논문 Algorithm 1 그대로)
> 목적: **정답에 도달하면서 retrieval 횟수가 최소**인 최적 경로(trajectory) 생성

### 3.1 자료구조
```python
from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass
class Step:
    q: str                               # 하위질문
    docs: Optional[List[str]]            # retrieve 분기면 문서 리스트, 아니면 None
    a: str                               # 중간답 (Intermediate answer)

Trajectory = List[Step]
```

### 3.2 우선순위 큐 초기화(최소 검색 경로 우선)
- **min-heap** 키: `(retrieval_count, len(h), tie_id, h)`
- 초기: `PQ ← {([x], r=0)}` (경로는 항상 **리스트**)

### 3.3 의사코드 (논문과 동일 흐름)
```python
import heapq, itertools

def binary_tree_search(x, gold_answer, T_max):
    tie = itertools.count()
    # h는 상태에서 (q_i, r_i) 쌍들의 리스트. 초기엔 원 질문만 담긴 경로 표현 [x].
    # 구현상 [x]는 “질문 헤더” 역할이며 첫 확장에서 q1을 생성한다.
    PQ = []
    heapq.heappush(PQ, (0, 0, next(tie), [x]))  # (retrieval_count, length, tie, h)

    while PQ:
        r_used, _, _, h = heapq.heappop(PQ)
        # 1) 다음 하위질문 생성
        q = M_generate_subquestion(h)  # "Follow up: ..."

        # 2) 종료 여부
        if M_should_terminate(q) or len(h) > T_max:
            o = M_generate_final_answer(h, q)  # "So the final answer is: ..."
            if is_equal(o, gold_answer):
                return extract_optimal_trajectory(h)  # 최적 경로 반환
            else:
                continue  # discard

        # 3) 분기 A: parametric (검색 없이 중간답)
        a_param = M_answer_parametric(h, q)
        h_param = h + [(q, a_param)]
        heapq.heappush(PQ, (r_used, len(h_param), next(tie), h_param))

        # 4) 분기 B: retrieve (검색 후 중간답)
        d = R(q)  # 외부 검색 (문서 리스트)
        a_retr = M_answer_with_docs(h, q, d)
        h_retr = h + [(q, (d, a_retr))]
        heapq.heappush(PQ, (r_used + 1, len(h_retr), next(tie), h_retr))

    return None  # 실패(정답 경로 미발견)
```

> 구현 주석
> - `M_*` 함수는 **단일 LLM** 호출로 통합 가능(하위질문, 종료/원자결정, 중간답/최종답 생성).
> - `is_equal` 은 합성 데이터 기준의 정답 일치 판정자(문자열 동등/규칙은 미정).
> - `extract_optimal_trajectory(h)`는 (q_i, r_i) 형태로 직렬화합니다.

---

## 4) 답변/출력 포맷(논문 부록 고정 문자열)
> 모델 출력은 아래 블록 **순서/머리말**을 반드시 포함해야 합니다.

```
Question: {x}

Follow up: {q_1}
Let's search the question in Wikipedia.  # (또는 on Wikipedia)
Context: {d_1_excerpt}
Intermediate answer: {a_1}

Follow up: {q_2}
... (필요 시 반복)

So the final answer is: {o}
```

**검증 규칙(간단)**
1) `Question:` → 하나 이상 `Follow up:`들 → (각각 뒤에 `Context:`와 `Intermediate answer:`) → 마지막 `So the final answer is:` 순서를 **보장**
2) “in Wikipedia” **또는** “on Wikipedia” 모두 허용

---

## 5) Stage I — Imitation Learning (논문식 Masked Loss)
- 데이터: §3의 BTS로 얻은 **최소 retrieval 경로** 궤적
- 목적: LLM이 **하위질문 생성, 종료/원자결정, 중간답 생성** 패턴을 **그대로 모방**
- **손실(개념)**: 각 스텝 i에 대해
  - \(\log P(q_i \mid s_{i-1})\) + \(\log P(a_i \mid s_{i-1}, q_i, d_i)\)
  - 단, **retrieved documents 텍스트는 마스킹**(모델이 원문을 암기하지 않도록)
- **하이퍼파라미터/전처리**: **미정**(논문 명시 없음)

---

## 6) Stage II — Chain of Calibration (CoC)
- 입력: Stage I로 학습된 모델과, **Algorithm 1로 도출한 최소 retrieval 경로**
- 절차: 각 하위질문 \(q_i\)에 대해
  - *preferred*(선호): 최적 경로에서 선택된 분기(예: *parametric* 또는 *retrieve*)
  - *rejected*(비선호): 반대 분기
  - (chosen, rejected) **선호쌍** 구성
- 목적식: 논문 CoC 식(로지스틱 \(\sigma\), **참조 모델** \(\pi_{ref}\), **온도/스케일** \(\beta\))을 그대로 사용해 **원자결정 보정**
- **세부 하이퍼파라미터**: **미정**(논문 명시 없음)

---

## 7) 온라인 추론 절차(서빙)
1. 초기 상태 \(s_0=[x]\)
2. 반복 (step t)
   - 하위질문 \(q_{t+1}\) 생성 (*Follow up: …*)
   - 종료/원자결정 \((\sigma, \delta)\) 동시 산출
   - \(\sigma=\texttt{terminate}\) → `So the final answer is: o` 출력 후 종료
   - \(\delta=\texttt{parametric}\) → 문서 없이 `Intermediate answer` 갱신
   - \(\delta=\texttt{retrieve}\) → `Let's search …` → `Context:` 추가 후 `Intermediate answer` 갱신
   - 상태에 \((q_{t+1}, r_{t+1})\) 축적하여 다음 스텝으로 진행
3. 예산 초과(미정, 구현 상수) 시 종료

---

## 8) 모듈/인터페이스(최소)
- **LLM (단일)**: `generate_subquestion / decide_terminate_and_atomic / generate_intermediate / generate_final` 를 하나의 프롬프트 체계로 통합 가능
- **Retriever R(q)**: 쿼리→문서 리스트; 세부 구현/인덱스/필터 **미정**
- **Serialization**: `Trajectory[Step(q, docs|None, a)]` 형태로 저장

---

## 9) 미정(unspecified) 항목 목록
- (1) `is_equal(o, y)`의 정답 판정 규칙/전처리(토크나이저/정규화)
- (2) 합성/서빙 예산 상수(최대 스텝 T, 최대 검색 횟수 등)
- (3) IL/CoC의 구체 하이퍼파라미터(학습률/배치/β/참조모델 등)

> 위 항목은 논문이 구체값을 제시하지 않으므로 **미정**으로 유지합니다.

---

## 10) 실행 스캐폴딩(평가 제외)
- `run_bts_data_synthesis.py`: Algorithm 1 실행 → 최적 궤적 JSONL 저장
- `train_stage1_il.py`: Stage I(IL) 학습 스크립트(마스킹 적용)
- `train_stage2_coc.py`: Stage II(CoC) 선호학습 스크립트
- `infer.py`: §7 절차로 온라인 추론(고정 포맷 출력)

---

## 부록 A — 포맷 템플릿(복붙용)
```
Question: {question}

Follow up: {subq_1}
Let's search the question in Wikipedia.
Context: {ctx_1}
Intermediate answer: {mid_1}

Follow up: {subq_2}
Let's search the question on Wikipedia.
Context: {ctx_2}
Intermediate answer: {mid_2}

So the final answer is: {final}
```

**간단 검증 함수(의사코드)**
```python
def validate_blocks(text: str) -> bool:
    keys = [
        'Question:', 'Follow up:',
        ('in Wikipedia', 'on Wikipedia'),
        'Context:', 'Intermediate answer:',
        'So the final answer is:'
    ]
    pos = -1
    for k in keys:
        if isinstance(k, tuple):
            i = min([text.find(s, pos+1) for s in k if text.find(s, pos+1) != -1] or [-1])
        else:
            i = text.find(k, pos+1)
        if i == -1 or i <= pos:
            return False
        pos = i
    return True
```

---

### 최종 체크리스트
- [x] MDP: 상태/행동/전이/보상 정의를 논문 표기대로 기술
- [x] BTS: **retrieval 최소 경로**를 찾는 Algorithm 1을 그대로 구현(두 분기 동시 확장, PQ는 retrieval count 우선)
- [x] Answer 포맷: 고정 문자열/순서 강제, `in|on Wikipedia` 허용
- [x] Stage I: **masked loss** 개념만 사용, 하이퍼파라미터 미정
- [x] Stage II: **CoC 목적식/선호쌍**만 사용, β/π_ref 구체값 미정
- [x] 평가/리랭커/규칙기반 모듈 미도입

