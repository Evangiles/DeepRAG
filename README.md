# DeepRAG: Deep Retrieval-Augmented Generation

## 개요

DeepRAG 논문의 완전한 구현체입니다. Binary Tree Search, Imitation Learning, Chain of Calibration을 통한 고급 검색 증강 생성 시스템을 제공합니다.

### 주요 특징 (논문 기반)

- **Binary Tree Search (BTS)**: MDP 프레임워크 기반 동적 검색 전략
- **Atomic Decision**: 검색 vs 매개변수 지식 선택 메커니즘
- **3-Stage Training Pipeline**:
  1. Binary Tree Search 사전 훈련
  2. Imitation Learning (IL) 
  3. Chain of Calibration (CoC)
- **한국어 금융/법률 데이터셋 최적화**

## 논문 아키텍처

```
DeepRAG Paper Implementation
├── MDP Framework            # Markov Decision Process 정의
├── Binary Tree Search       # 트리 구조 추론 알고리즘
├── Atomic Decision          # 검색/비검색 결정 모듈
├── Training Pipeline        # 3단계 훈련 프로세스
│   ├── Stage I: IL         # Teacher trajectory 기반 학습
│   └── Stage II: CoC       # 선호도 기반 보정
└── Evaluation              # 성능 평가 시스템
```

## 현재 상태

**✅ 준비 완료:**
- Korean QA 데이터셋: `151.금융,_법률_문서_기계독해_데이터/TL_multiple_choice.json` 
- 벡터 데이터베이스: `vectordb/unified/` (FAISS + BGE-M3)
- 데이터 로더 및 유틸리티
- 환경 설정 (uv + Python 3.11)

**✅ 구현 완료:**
- [x] MDP 프레임워크 구현 (Step, Trajectory, RAGState, RAGAction)
- [x] Binary Tree Search Algorithm 1 (논문 정확히 구현)
- [x] Atomic Decision (retrieve/parametric 자동 결정)
- [x] 실제 LLM 로딩 (Qwen2.5-32B-Instruct)
- [x] vLLM 기반 고속 추론 및 배치 처리
- [x] Gold Context 기반 Teacher Trajectory 생성
- [x] 데이터 합성 파이프라인 (BTS 기반)

**🚧 구현 예정:**
- [ ] Stage I: Imitation Learning (IL) with masked loss
- [ ] Stage II: Chain of Calibration (CoC) with DPO

## 개발 환경

```bash
# UV 가상환경 활성화
uv venv
source .venv/bin/activate

# 패키지 설치
uv pip install torch transformers faiss-cpu sentence-transformers vllm

# vLLM 데이터 합성 실행 (권장)
uv run python run_data_synthesis.py \
    --num_samples 100 \
    --use_vllm \
    --batch_size 8 \
    --output ./output/teacher_trajectories.json

# 일반 모드 실행
uv run python run_data_synthesis.py \
    --num_samples 10 \
    --output ./output/teacher_trajectories.json
```

## vLLM 최적화

이 구현체는 IR 데이터 합성을 위해 vLLM을 활용하여 대폭적인 속도 향상을 제공합니다:

### vLLM 특징
- **4GPU 텐서 병렬 처리** (tensor_parallel_size=4)  
- **배치 추론** (batch_size=8-32)
- **Eager mode** (메모리 안정성)
- **최대 32 concurrent sequences**

### 성능 비교 (추정)
- **일반 모드**: ~30초/샘플
- **vLLM 모드**: ~3-5초/샘플 (6-10배 빠름)
- **배치 처리**: 추가 2-3배 효율성 향상

## 참고 논문

- **DeepRAG**: 2502.01142v2.pdf (프로젝트 루트에 위치)
- **Base Model**: Qwen/Qwen2.5-32B-Instruct
- **Embedding**: BAAI/bge-m3
- **vLLM**: 고속 LLM 추론 엔진

## 라이센스

MIT License