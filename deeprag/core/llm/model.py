"""
DeepRAG LLM - DESIGN_SPEC.md §8 단일 LLM 모든 M_* 함수 처리 (vLLM 기반, 4GPU)
논문의 IR 데이터 합성을 위한 vLLM 최적화
"""

from typing import List, Dict, Any, Optional
import torch
from ...configs import DEFAULT_CONFIG
from ...utils.simple_logger import logger

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("⚠️ vLLM 미설치, fallback 모드로 동작합니다.")


class DeepRAGLLM:
    """
    논문의 단일 LLM - 모든 M_* 함수를 일관 처리
    - M_generate_subquestion(h)
    - M_should_terminate(q)
    - M_answer_parametric(h, q)
    - M_answer_with_docs(h, q, d)
    - M_generate_final_answer(h, q)
    """

    def __init__(
        self,
        config=None,
        use_vllm=True,
        tensor_parallel_size: Optional[int] = None,   # ← 4GPU 병렬 크기
        gpu_memory_utilization: Optional[float] = None,
        max_model_len: Optional[int] = None,
    ):
        """
        Args:
            config: 설정 (None이면 기본값)
            use_vllm: vLLM 사용 여부
            tensor_parallel_size: vLLM 텐서 병렬 크기(기본값: config 또는 1)
            gpu_memory_utilization: GPU 메모리 사용률(0~1)
            max_model_len: 최대 컨텍스트 길이
        """
        self.config = config or DEFAULT_CONFIG
        self.use_vllm = use_vllm and VLLM_AVAILABLE
        # logger.info(f"vLLM 사용 설정: {self.use_vllm} (VLLM_AVAILABLE={VLLM_AVAILABLE})")

        # ---- 새 파라미터 (config와 병합)
        cfg_model = getattr(self.config, "model", None)
        self.tp_size = (
            tensor_parallel_size
            or (getattr(cfg_model, "tensor_parallel_size", None) if cfg_model else None)
            or 1
        )
        self.gpu_mem_util = (
            gpu_memory_utilization
            or (getattr(cfg_model, "gpu_memory_utilization", None) if cfg_model else None)
            or 0.90
        )
        self.max_model_len = (
            max_model_len
            or (getattr(cfg_model, "max_model_len", None) if cfg_model else None)
            or 4096
        )

        self.model_name = getattr(cfg_model, "base_model", "Qwen/Qwen2.5-32B-Instruct")
        self.temperature = getattr(cfg_model, "temperature", 0.7)
        self.do_sample = getattr(cfg_model, "do_sample", True)
        self.device_pref = getattr(cfg_model, "device", "auto")

        self.model = None
        self.tokenizer = None
        self.sampling_params = None
        self.device = None
        self._initialized = False

    def _num_visible_gpus(self) -> int:
        try:
            return torch.cuda.device_count()
        except Exception:
            return 0

    def initialize(self):
        """실제 모델 로딩 (vLLM 우선)"""
        if self._initialized:
            return

        num_gpus = self._num_visible_gpus()
        # logger.info(f"LLM 초기화: {self.model_name} | visible GPUs={num_gpus} | tp_size={self.tp_size}")

        # GPU 메모리 정리
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # logger.info("GPU 메모리 정리 완료")

        # --- vLLM 경로
        if self.use_vllm:
            try:
                if num_gpus == 0 and self.tp_size > 1:
                    self.tp_size = 1
                
                if num_gpus < self.tp_size:
                    self.tp_size = max(1, num_gpus)

                # logger.info(f"vLLM 초기화 시작: {self.model_name}")
                # logger.info(f"텐서 병렬성: {self.tp_size}, GPU 메모리 사용률: {self.gpu_mem_util}")
                
                self.model = LLM(
                    model=self.model_name,
                    trust_remote_code=True,
                    tensor_parallel_size=self.tp_size,     # ← 4GPU 분산
                    gpu_memory_utilization=self.gpu_mem_util,
                    max_model_len=self.max_model_len,
                    dtype="bfloat16",  # 메모리 효율성
                    disable_custom_all_reduce=True,  # 메모리 절약
                    enforce_eager=True,  # torch.compile 비활성화로 메모리 안정성 향상
                    enable_prefix_caching=False,  # IR 합성에서는 prefix cache 불필요
                    max_num_seqs=32,  # 배치 크기 조정 (데이터 합성 최적화)
                )

                # IR 데이터 합성용 기본 샘플링 파라미터
                self.sampling_params = SamplingParams(
                    temperature=self.temperature,
                    max_tokens=200,  # 각 함수에서 override 가능
                    top_p=0.9,
                    stop=None,
                    skip_special_tokens=True,  # 특수 토큰 제거
                )

                self._initialized = True
                # logger.info("vLLM 초기화 완료")
                return

            except Exception as e:
                logger.error(f"vLLM 초기화 실패: {e}")
                self.use_vllm = False  # 폴백

        # --- Transformers 폴백 경로 (4GPU 자동 할당)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            # 디바이스 결정
            if self.device_pref == "auto":
                if torch.cuda.is_available():
                    device_map = "auto"   # 여러 GPU 자동 분산
                    self.device = None    # generate에서 device_map 사용
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    device_map = None
                    self.device = "mps"
                else:
                    device_map = None
                    self.device = "cpu"
            else:
                # 사용자가 명시한 경우
                device_map = "auto" if self.device_pref == "cuda" else None
                self.device = None if device_map == "auto" else self.device_pref

            # logger.info(f"Transformers 모드 시작 | device_map={device_map} | device={self.device}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # pad_token 설정 (attention mask 경고 해결)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                device_map=device_map,           # ← 여러 GPU 자동 분산
                trust_remote_code=True
            )

            if self.device and self.device != "cpu":
                self.model = self.model.to(self.device)

            self._initialized = True
            # logger.info("Transformers 초기화 완료")

        except Exception as e:
            logger.error(f"LLM 로딩 실패: {e}")
            logger.warning("Mock LLM으로 폴백")
            self._initialized = True  # mock 경로로 진행

    # ---------- 이하 M_* 함수들은 그대로 ----------
    # generate_subquestion / should_terminate / answer_parametric /
    # answer_with_docs / generate_final_answer / _format_trajectory_for_prompt /
    # _generate_text / generate_batch
    # (본문 로직은 그대로 두고, _generate_text 내부가 4GPU 설정을 활용함)

    def generate_subquestion(self, h: List) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            fallback = "무엇에 대해 더 자세히 알아야 할까?" if len(h) == 1 else "추가로 필요한 정보는 무엇인가?"
            logger.log_llm_call("generate_subquestion", f"History: {h}", fallback, "FALLBACK - Model not initialized")
            return fallback

        context = self._format_trajectory_for_prompt(h)
        prompt = f"""{context}

당신의 목표는 다음 추론 스텝을 위한 "검색친화적인" 추가 질문 1개를 만드는 것입니다.

규칙:
- 반드시 한 줄만 출력: "Follow up: ..." (그 외 텍스트 금지)
- 의문형/경어/추가 설명 금지. 마침표/물음표 없이 핵심 키워드만.
- 질문에 연/월/일/버전/단위(%, 억원 등)가 있으면 반드시 포함.
- 숫자/비율/정의 등 답변 타입이 명확하면 관련 키워드 포함(예: "비율", "%", "정의").

예시:
Q: "베이비 부머 가운데 2011년에 성년이 되지 않은 자녀를 둔 비율은?"
→ Follow up: 2011년 베이비 부머 18세 미만 자녀 보유 비율 

Follow up:"""
        
        response = self._generate_text(prompt, max_tokens=24, function_name="SUBQUERY")
        result = response.split("Follow up:", 1)[-1].strip() if "Follow up:" in response else response.strip()
        # 후처리: 접속사/의문형 제거
        result = result.replace("또한", "").replace("그리고", "").replace("혹은", "")
        result = result.rstrip("?.!，。！？").strip()
        
        logger.log_llm_call("generate_subquestion", prompt, result)
        return result

    def should_terminate(self, q: str, h: List = None) -> bool:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            fallback = any(k in q for k in ["충분", "완전", "최종", "결론"])
            logger.log_llm_call("should_terminate", f"Query: {q}, History: {h}", str(fallback), "FALLBACK - Model not initialized")
            return fallback

        # 히스토리가 있으면 컨텍스트 포함
        context = self._format_trajectory_for_prompt(h) if h else f"Question: {q}"
        
        prompt = f"""{context}

Follow up: {q}

지금까지의 정보만으로 첫 질문에 정확하고 완결된 답을 낼 수 있습니까?
판단 기준:
- 첫 질문이 요구한 핵심을 충족(사실/정의/절차/수치/근거 등)했다면 → 종료
- 아직 핵심이 빠져 있거나, 답이 모호/불완전하면 → 계속

답변은 "종료" 또는 "계속"으로만 하세요.
답변:"""
        response = self._generate_text(prompt, max_tokens=50, function_name="TERMINATE")
        llm_terminate = "종료" in response or "terminate" in response.lower()

        result = llm_terminate

        step_info = f"LLM terminate: {llm_terminate}"
        logger.log_llm_call("should_terminate", prompt, response, step_info)
        return result

    def answer_parametric(self, h: List, q: str) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            fallback = f"[Parametric] {q}에 대한 답변입니다."
            logger.log_llm_call("answer_parametric", f"History: {h}, Query: {q}", fallback, "FALLBACK - Model not initialized")
            return fallback
        
        context = self._format_trajectory_for_prompt(h)
        
        prompt = f"""{context}

Follow up: {q}

추가 자료 없이 기존 대화 맥락과 내부 지식만으로 이 질문에 답하세요. 한국어로 답변하세요.

Intermediate answer:"""
        response = self._generate_text(prompt, max_tokens=100, function_name="PARAMETRIC")
        
        logger.log_llm_call("answer_parametric", prompt, response)
        return response

    def answer_with_docs(self, h: List, q: str, docs: List[str]) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            fallback = f"[Retrieved] 검색된 {len(docs)}개 문서를 바탕으로, {q}에 대한 답변입니다."
            logger.log_llm_call("answer_with_docs", f"History: {h}, Query: {q}, Docs: {docs}", fallback, "FALLBACK - Model not initialized")
            return fallback
        
        # 검색 결과를 먼저 로그
        logger.log_retrieval(q, docs)
        
        context = self._format_trajectory_for_prompt(h)
        
        # 전체 documents 내용을 사용
        doc_context = "\n".join(docs) if docs else ""
        
        prompt = f"""{context}

Follow up: {q}
Let's search the question in Wikipedia.

검색된 문서 내용:
{doc_context}

**중요**: 위 문서에서 정확한 숫자, 비율, 통계를 찾아서 그대로 사용하세요.
- 문서에 질문과 관련된 통계가 있으면 그대로 인용
- 절대로 추정하거나 대략적인 숫자를 만들지 마세요
- 문서에 답이 없으면 "문서에서 찾을 수 없습니다"라고 답하세요
- 반드시 한국어로 답변하세요

질문: {q}

Intermediate answer:"""
        response = self._generate_text(prompt, max_tokens=150, function_name="RETRIEVE")
        
        logger.log_llm_call("answer_with_docs", prompt, response)
        return response

    def generate_final_answer(self, h: List, q: str) -> str:
        self.initialize()
        if not self.model or (not self.use_vllm and not self.tokenizer):
            fallback = "최종 답변입니다."
            logger.log_llm_call("generate_final_answer", f"History: {h}, Query: {q}", fallback, "FALLBACK - Model not initialized")
            return fallback
            
        context = self._format_trajectory_for_prompt(h)
        prompt = f"""{context}

Follow up: {q}

위의 정보를 종합하여 최종 답변을 제시하세요. 반드시 한국어로 답변하세요.

So the final answer is:"""
        response = self._generate_text(prompt, max_tokens=200, function_name="FINAL")
        
        logger.log_llm_call("generate_final_answer", prompt, response)
        return response

    def _format_trajectory_for_prompt(self, h: List) -> str:
        if len(h) <= 1:
            return f"Question: {h[0]}\n\n"
        formatted = f"Question: {h[0]}\n\n"
        for item in h[1:]:
            if isinstance(item, tuple) and len(item) == 2:
                q, r = item
                formatted += f"Follow up: {q}\n"
                if isinstance(r, tuple) and len(r) == 2:
                    d, a = r
                    formatted += "Let's search the question in Wikipedia.\n"
                    formatted += f"Context: {' '.join(d[:2])[:100]}...\n"
                    formatted += f"Intermediate answer: {a}\n\n"
                else:
                    formatted += f"Intermediate answer: {r}\n\n"
        return formatted.strip()

    def _generate_text(self, prompt: str, max_tokens: int = 100, function_name: str = "unknown") -> str:
        if not self.model:
            return "Mock 응답입니다."
        
        try:
            if self.use_vllm:
                # 서브쿼리용 샘플링 파라미터 최적화
                if function_name == "SUBQUERY":
                    sampling_params = SamplingParams(
                        temperature=0.2,  # 낮은 창의성 (결정적)
                        max_tokens=max_tokens,
                        top_p=0.6,       # 좁은 선택폭
                        stop=["\n", "Intermediate answer:", "Let's"],  # 첫 줄에서 중단
                        repetition_penalty=1.05,
                        skip_special_tokens=True,
                    )
                else:
                    # 기본 샘플링 파라미터
                    sampling_params = SamplingParams(
                        temperature=self.temperature,
                        max_tokens=max_tokens,
                        top_p=0.9,
                        stop=None,
                        skip_special_tokens=True,
                    )
                # 단일 프롬프트도 배치로 처리 (vLLM 최적화)
                outputs = self.model.generate([prompt], sampling_params)
                response = outputs[0].outputs[0].text.strip()
            else:
                if not self.tokenizer:
                    return "Tokenizer 오류입니다."
                inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=min(2048, self.max_model_len))
                # device_map="auto"일 때도 첫 번째 GPU로 보내기
                target_device = next(self.model.parameters()).device
                inputs = inputs.to(target_device)
                with torch.no_grad():
                    outputs = self.model.generate(
                        inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                        max_new_tokens=max_tokens,
                        temperature=self.temperature,
                        do_sample=self.do_sample,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
                generated = outputs[0][inputs.input_ids.shape[1]:]
                response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            
            
            return response
        except Exception as e:
            logger.error(f"[{function_name}] 텍스트 생성 실패: {e}")
            return "생성 오류입니다."

    def generate_batch(self, prompts: List[str], max_tokens: int = 100) -> List[str]:
        """IR 데이터 합성을 위한 고효율 배치 추론"""
        if not self.model:
            return ["Mock 응답입니다."] * len(prompts)
        
        if not prompts:
            return []
            
        try:
            if self.use_vllm:
                # vLLM 배치 추론 (IR 합성 최적화)
                logger.debug(f"vLLM 배치 추론 시작: {len(prompts)}개 프롬프트")
                
                sampling_params = SamplingParams(
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                    top_p=0.9,
                    stop=None,
                    skip_special_tokens=True,
                )
                
                outputs = self.model.generate(prompts, sampling_params)
                results = [o.outputs[0].text.strip() for o in outputs]
                
                logger.debug(f"vLLM 배치 추론 완료: {len(results)}개 결과")
                return results
            else:
                # Transformers 폴백 (순차 처리)
                logger.debug(f"Transformers 순차 처리 시작: {len(prompts)}개 프롬프트")
                return [self._generate_text(p, max_tokens) for p in prompts]
                
        except Exception as e:
            logger.error(f"배치 생성 실패: {e}")
            return ["생성 오류입니다."] * len(prompts)
    
    def generate_batch_with_progress(self, prompts: List[str], max_tokens: int = 100, 
                                   batch_size: int = 8) -> List[str]:
        """
        큰 배치를 작은 단위로 나누어 진행률 표시와 함께 처리
        IR 데이터 합성 시 대량 궤적 생성용
        """
        if not prompts:
            return []
            
        if self.use_vllm and len(prompts) <= batch_size:
            # vLLM이고 배치가 작으면 한 번에 처리
            return self.generate_batch(prompts, max_tokens)
        
        # 큰 배치를 작은 단위로 분할
        results = []
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            # logger.info(f"배치 처리 중: {i + 1}-{min(i + batch_size, len(prompts))}/{len(prompts)}")
            
            batch_results = self.generate_batch(batch_prompts, max_tokens)
            results.extend(batch_results)
            
        return results
