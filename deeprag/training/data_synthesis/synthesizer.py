"""
Teacher Trajectory Generator - BTS 기반 데이터 합성
DESIGN_SPEC.md에 따른 최적 경로 생성
"""

import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass, asdict
import time

from ...core.bts import BinaryTreeSearch
from ...core.llm import DeepRAGLLM
from ...core.retrieval import DeepRAGRetriever
from ...core.mdp import Step, Trajectory, RewardFunction
from ...data.loaders import QADataLoader
from ...configs import DEFAULT_CONFIG
from ...configs.paper_settings import BudgetManager
from .context_splitter import GoldContextRetriever

logger = logging.getLogger(__name__)

class VLLMBatchProcessor:
    """vLLM 배치 처리 최적화"""
    
    def __init__(self, llm: 'DeepRAGLLM'):
        self.llm = llm
        
    def batch_generate_subquestions(self, trajectories: List[List]) -> List[str]:
        """서브쿼리 배치 생성"""
        prompts = []
        for h in trajectories:
            context = self.llm._format_trajectory_for_prompt(h)
            prompt = f"""{context}

다음으로 물어볼 구체적인 질문을 생성하세요. "Follow up:"으로 시작해주세요.

Follow up:"""
            prompts.append(prompt)
        
        responses = self.llm.generate_batch(prompts, max_tokens=50)
        
        # "Follow up:" 이후 텍스트만 추출
        subqueries = []
        for response in responses:
            if "Follow up:" in response:
                subquery = response.split("Follow up:", 1)[-1].strip()
            else:
                subquery = response.strip()
            subqueries.append(subquery)
        
        return subqueries
    
    def batch_should_terminate(self, queries: List[str]) -> List[bool]:
        """종료 판단 배치 처리"""
        prompts = []
        for q in queries:
            prompt = f"""질문: "{q}"

이 질문으로 충분히 답변할 수 있는지 판단하세요. 
더 이상 추가 정보가 필요하지 않다면 "종료", 더 필요하다면 "계속"이라고 답하세요.

답변:"""
            prompts.append(prompt)
        
        responses = self.llm.generate_batch(prompts, max_tokens=10)
        return ["종료" in response or "terminate" in response.lower() for response in responses]

@dataclass
class SynthesizedTrajectory:
    """합성된 Teacher Trajectory"""
    question: str                # 원본 질문
    gold_answer: str            # 정답  
    trajectory: List[Dict]      # Step들의 직렬화된 형태
    final_answer: str           # BTS가 생성한 최종 답변
    total_retrievals: int       # 총 검색 횟수
    synthesis_time: float       # 합성 소요 시간
    reward: float               # 보상값
    success: bool               # 정답 여부

class TeacherTrajectoryGenerator:
    """
    BTS 기반 Teacher Trajectory 생성기
    - 정답이 있는 QA 데이터로 BTS 실행  
    - 성공한 궤적만 저장 (정답 찾은 경우)
    - Stage I, II 훈련용 데이터로 사용
    - 보상 함수는 데이터 합성의 경로 선택 기준으로만 사용
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: 설정 (None이면 기본값)
        """
        self.config = config or DEFAULT_CONFIG
        self.qa_loader = QADataLoader(self.config.data)
        self.llm = DeepRAGLLM(self.config, use_vllm=True)  # vLLM 강제 사용
        self.retriever = DeepRAGRetriever(self.config)
        self.gold_retriever = GoldContextRetriever(num_chunks=2)  # Gold context 검색기 (max_steps=2에 맞춤)
        self.reward_fn = RewardFunction()
        self.budget_manager = BudgetManager(self.config.paper_settings)
        
        # BTS 초기화는 나중에 (LLM 함수들 준비 후)
        self.bts = None
        self.batch_processor = None
        self._initialized = False
        
    def initialize(self):
        """초기화"""
        if self._initialized:
            return
            
        # logger.info("Teacher Trajectory Generator 초기화 중...")
        
        # QA 데이터 로드
        self.qa_data = self.qa_loader.load_qa_dataset()
        # logger.info(f"QA 데이터 로드 완료: {len(self.qa_data)}개 샘플")
        
        # LLM과 Retriever 초기화
        self.llm.initialize()
        self.retriever.initialize()
        
        # BTS용 LLM 함수들 준비
        llm_functions = {
            'generate_subquestion': self.llm.generate_subquestion,
            'should_terminate': self.llm.should_terminate,
            'answer_parametric': self.llm.answer_parametric,
            'answer_with_docs': self.llm.answer_with_docs,
            'generate_final_answer': self.llm.generate_final_answer
        }
        
        # BTS 초기화 (gold context retriever 사용)
        self.bts = BinaryTreeSearch(
            llm_functions=llm_functions,
            retrieval_function=self.gold_retriever.retrieve_next_chunk,
            max_steps=self.config.bts.max_steps_T
        )
        
        # vLLM 배치 처리기 초기화 (먼저)
        if self.llm.use_vllm:
            self.batch_processor = VLLMBatchProcessor(self.llm)
            # logger.info("vLLM 배치 처리기 활성화")
            
            # BTS에 vLLM 배치 처리기 등록
            if hasattr(self.bts, 'set_batch_processor'):
                self.bts.set_batch_processor(self.batch_processor)
        
        self._initialized = True
        # logger.info("Teacher Trajectory Generator 초기화 완료")
    
    def generate_trajectories(self, 
                            num_samples: Optional[int] = None,
                            output_path: Optional[str] = None,
                            auto_tune_budget: bool = True) -> List[SynthesizedTrajectory]:
        """
        Teacher Trajectory 생성
        
        Args:
            num_samples: 생성할 샘플 수 (None이면 전체)
            output_path: 저장할 경로
            auto_tune_budget: BTS 예산 자동 조정 여부
            
        Returns:
            List[SynthesizedTrajectory]: 생성된 궤적들
        """
        self.initialize()
        
        if num_samples is None:
            num_samples = len(self.qa_data)
        
        # logger.info(f"Teacher Trajectory 생성 시작: {num_samples}개 샘플")
        
        synthesized_trajectories = []
        successful_count = 0
        start_time = time.time()
        
        for i, qa_sample in enumerate(self.qa_data[:num_samples]):
            try:
                # logger.info(f"진행률: {i+1}/{num_samples} - 성공: {successful_count}")
                
                # 질문과 정답 추출
                question = qa_sample['question']
                gold_answer = qa_sample['answer_text']
                
                logger.debug(f"처리 중: Q='{question}', A='{gold_answer}'")
                
                # Gold context 초기화
                self.gold_retriever.initialize_qa(qa_sample)
                
                # BTS로 최적 경로 생성
                synthesis_start = time.time()
                trajectory = self.bts.search(question, gold_answer)
                synthesis_time = time.time() - synthesis_start
                
                # Gold context 초기화 (다음 QA를 위해)
                self.gold_retriever.reset()
                
                if trajectory is not None:
                    # 성공한 경우
                    successful_count += 1
                    
                    # 최종 답변 추출 (궤적의 마지막 스텝)
                    final_answer = trajectory[-1].a if trajectory else ""
                    
                    # 상태 생성 (보상 계산용)
                    from ...core.mdp.structures import RAGState
                    final_state = RAGState(x=question, trajectory=trajectory)
                    
                    # 보상 계산
                    reward = self.reward_fn.compute_reward(
                        final_answer, gold_answer, final_state
                    )
                    
                    # 예산 관리 (성공한 궤적 길이 기록)
                    self.budget_manager.record_trajectory_length(len(trajectory))
                    
                    # Trajectory 직렬화
                    trajectory_dicts = [
                        {
                            'q': step.q,
                            'docs': step.docs,
                            'a': step.a,
                            'is_parametric': step.is_parametric,
                            'is_retrieve': step.is_retrieve
                        }
                        for step in trajectory
                    ]
                    
                    # SynthesizedTrajectory 생성
                    synth_trajectory = SynthesizedTrajectory(
                        question=question,
                        gold_answer=gold_answer,
                        trajectory=trajectory_dicts,
                        final_answer=final_answer,
                        total_retrievals=final_state.total_retrievals,
                        synthesis_time=synthesis_time,
                        reward=reward,
                        success=True
                    )
                    
                    synthesized_trajectories.append(synth_trajectory)
                    
                    logger.debug(f"성공! retrieval={final_state.total_retrievals}, "
                               f"steps={len(trajectory)}, reward={reward}")
                else:
                    # 실패한 경우
                    logger.debug("BTS 실패: 정답 경로 미발견")
                
            except Exception as e:
                logger.error(f"샘플 {i+1} 처리 실패: {e}")
                continue
        
        total_time = time.time() - start_time
        success_rate = successful_count / num_samples if num_samples > 0 else 0
        
        # logger.info(f"Teacher Trajectory 생성 완료:")
        # logger.info(f"  - 총 시간: {total_time:.1f}초")
        # logger.info(f"  - 성공률: {success_rate:.1%} ({successful_count}/{num_samples})")
        
        if synthesized_trajectories:
            avg_retrievals = sum(t.total_retrievals for t in synthesized_trajectories) / len(synthesized_trajectories)
            avg_steps = sum(len(t.trajectory) for t in synthesized_trajectories) / len(synthesized_trajectories)
            # logger.info(f"  - 평균 검색 횟수: {avg_retrievals:.1f}")
            # logger.info(f"  - 평균 스텝 수: {avg_steps:.1f}")
        
        # 예산 자동 조정
        if auto_tune_budget and synthesized_trajectories:
            new_budget = self.budget_manager.auto_tune_budget()
            if hasattr(self.bts, 'T_max'):
                self.bts.T_max = new_budget
                # logger.info(f"BTS 예산 업데이트: {new_budget}")
        
        # 결과 저장
        if output_path:
            self._save_trajectories(synthesized_trajectories, output_path)
        
        return synthesized_trajectories
    
    def generate_trajectories_batch(self, 
                                  num_samples: Optional[int] = None,
                                  batch_size: int = 8,
                                  output_path: Optional[str] = None) -> List[SynthesizedTrajectory]:
        """
        vLLM 배치 처리로 궤적 생성 (고속)
        
        Args:
            num_samples: 생성할 샘플 수
            batch_size: 배치 크기
            output_path: 저장 경로
            
        Returns:
            생성된 궤적들
        """
        self.initialize()
        
        if not self.llm.use_vllm:
            logger.warning("vLLM 비활성화됨, 일반 모드로 폴백")
            return self.generate_trajectories(num_samples, output_path, False)
        
        if num_samples is None:
            num_samples = len(self.qa_data)
            
        # logger.info(f"vLLM 배치 모드로 Teacher Trajectory 생성: {num_samples}개 샘플, 배치크기: {batch_size}")
        
        synthesized_trajectories = []
        successful_count = 0
        start_time = time.time()
        
        # 배치 단위로 처리
        for batch_start in range(0, num_samples, batch_size):
            batch_end = min(batch_start + batch_size, num_samples)
            batch_samples = self.qa_data[batch_start:batch_end]
            
            # logger.info(f"배치 처리: {batch_start+1}-{batch_end}/{num_samples}")
            
            # 배치 내 각 샘플 처리
            for i, qa_sample in enumerate(batch_samples):
                try:
                    question = qa_sample['question']
                    gold_answer = qa_sample['answer_text']
                    
                    logger.debug(f"배치 처리 중: Q='{question}', A='{gold_answer}'")
                    
                    # Gold context 초기화 (중요!)
                    self.gold_retriever.initialize_qa(qa_sample)
                    
                    # BTS 실행 (현재 BTS는 단일 모드이므로 개별 처리)
                    synthesis_start = time.time()
                    trajectory = self.bts.search(question, gold_answer)
                    synthesis_time = time.time() - synthesis_start
                    
                    # Gold context 초기화 (다음 QA를 위해)
                    self.gold_retriever.reset()
                    
                    if trajectory is not None:
                        successful_count += 1
                        
                        # 최종 답변과 보상 계산
                        final_answer = trajectory[-1].a if trajectory else ""
                        
                        from ...core.mdp.structures import RAGState
                        final_state = RAGState(x=question, trajectory=trajectory)
                        
                        reward = self.reward_fn.compute_reward(
                            final_answer, gold_answer, final_state
                        )
                        
                        # 성공 판정
                        success = self._evaluate_success(final_answer, gold_answer)
                        
                        # 디버깅용 로깅
                        # logger.info(f"[DEBUG] 질문: {question}")
                        # logger.info(f"[DEBUG] 정답: {gold_answer}")
                        # logger.info(f"[DEBUG] 생성답: {final_answer}")
                        # logger.info(f"[DEBUG] 성공: {success}")
                        
                        # 검색 횟수 계산
                        total_retrievals = sum(1 for step in trajectory if step.docs is not None)
                        
                        # SynthesizedTrajectory 생성
                        synth_trajectory = SynthesizedTrajectory(
                            question=question,
                            gold_answer=gold_answer,
                            trajectory=[self._step_to_dict(step) for step in trajectory],
                            final_answer=final_answer,
                            total_retrievals=total_retrievals,
                            synthesis_time=synthesis_time,
                            reward=reward,
                            success=success
                        )
                        
                        synthesized_trajectories.append(synth_trajectory)
                        
                        logger.debug(f"성공: Q='{question}' -> A='{final_answer}' (보상: {reward:.3f})")
                    else:
                        logger.debug(f"실패: Q='{question}'")
                        
                except Exception as e:
                    logger.error(f"배치 샘플 {batch_start + i + 1} 처리 실패: {e}")
            
            # 중간 저장 (배치마다)
            if output_path and synthesized_trajectories:
                self._save_trajectories(synthesized_trajectories, output_path)
        
        # 최종 통계
        elapsed_time = time.time() - start_time
        success_rate = successful_count / num_samples if num_samples > 0 else 0
        
        # logger.info(f"vLLM 배치 궤적 생성 완료!")
        # logger.info(f"  성공률: {success_rate:.1%} ({successful_count}/{num_samples})")
        # logger.info(f"  총 시간: {elapsed_time:.1f}초")
        # logger.info(f"  평균 시간: {elapsed_time/num_samples:.2f}초/샘플")
        
        return synthesized_trajectories
    
    def _evaluate_success(self, final_answer: str, gold_answer: str) -> bool:
        """
        성공 판정 - 관대한 기준으로 설정
        """
        if not final_answer or not gold_answer:
            return False
        
        # 간단한 포함 관계 체크 (매우 관대)
        final_clean = final_answer.strip().lower()
        gold_clean = gold_answer.strip().lower()
        
        # 1. 정확 일치
        if final_clean == gold_clean:
            return True
        
        # 2. 부분 포함 (한국어 띄어쓰기 등 고려)
        if gold_clean in final_clean or final_clean in gold_clean:
            return True
        
        # 3. 숫자 답변인 경우 관대한 매칭
        try:
            # 숫자 추출 시도
            import re
            final_numbers = re.findall(r'[\d.,]+%?', final_clean)
            gold_numbers = re.findall(r'[\d.,]+%?', gold_clean)
            
            if final_numbers and gold_numbers:
                # 첫 번째 숫자가 비슷하면 성공으로 판정
                final_num = final_numbers[0].replace(',', '').replace('%', '')
                gold_num = gold_numbers[0].replace(',', '').replace('%', '')
                
                try:
                    final_val = float(final_num)
                    gold_val = float(gold_num)
                    # 10% 오차 내면 성공
                    if abs(final_val - gold_val) / max(abs(gold_val), 1) < 0.1:
                        return True
                except:
                    pass
        except:
            pass
        
        # 4. 키워드 기반 부분 매칭 (매우 관대)
        gold_keywords = set(gold_clean.split())
        final_keywords = set(final_clean.split())
        
        if len(gold_keywords) > 0:
            overlap = len(gold_keywords & final_keywords)
            overlap_ratio = overlap / len(gold_keywords)
            
            # 30% 이상 키워드 겹치면 성공으로 판정
            if overlap_ratio >= 0.3:
                return True
        
        return False
    
    def _step_to_dict(self, step: 'Step') -> Dict:
        """Step을 딕셔너리로 변환"""
        return {
            'q': step.q,
            'docs': step.docs,
            'a': step.a,
            'is_parametric': step.is_parametric,
            'is_retrieve': step.is_retrieve
        }
    
    def _save_trajectories(self, trajectories: List[SynthesizedTrajectory], output_path: str):
        """궤적들을 파일로 저장"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 통계 정보 계산
        successful_trajectories = [t for t in trajectories if t.success]
        stats = {
            'total_trajectories': len(trajectories),
            'successful_trajectories': len(successful_trajectories),
            'success_rate': len(successful_trajectories) / len(trajectories) if trajectories else 0,
            'avg_synthesis_time': sum(t.synthesis_time for t in trajectories) / len(trajectories) if trajectories else 0,
            'avg_retrievals': sum(t.total_retrievals for t in successful_trajectories) / len(successful_trajectories) if successful_trajectories else 0,
            'avg_steps': sum(len(t.trajectory) for t in successful_trajectories) / len(successful_trajectories) if successful_trajectories else 0,
            'avg_reward': sum(t.reward for t in successful_trajectories) / len(successful_trajectories) if successful_trajectories else 0
        }
        
        # 메타데이터
        metadata = {
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'algorithm': 'Binary Tree Search (Algorithm 1)',
            'paper_faithful': True,
            'config': {
                'max_steps_T': self.config.bts.max_steps_T,
                'auto_tune_budget': self.config.bts.auto_tune_budget,
                'base_model': self.config.model.base_model
            },
            'statistics': stats
        }
        
        # 데이터 직렬화
        output_data = {
            'metadata': metadata,
            'trajectories': [asdict(trajectory) for trajectory in trajectories]
        }
        
        # JSON 저장
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        # logger.info(f"Teacher Trajectory 저장 완료: {output_file}")
        # logger.info(f"통계 - 총 {len(trajectories)}개, 성공 {len(successful_trajectories)}개 ({stats['success_rate']:.1%})")
    
    def load_trajectories(self, trajectory_path: str) -> List[SynthesizedTrajectory]:
        """저장된 궤적 로드"""
        with open(trajectory_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        trajectories = []
        for traj_dict in data['trajectories']:
            trajectory = SynthesizedTrajectory(**traj_dict)
            trajectories.append(trajectory)
        
        # logger.info(f"Teacher Trajectory 로드 완료: {len(trajectories)}개")
        return trajectories
    
    def get_statistics(self, trajectories: List[SynthesizedTrajectory]) -> Dict[str, Any]:
        """궤적 통계 정보"""
        if not trajectories:
            return {}
        
        successful = [t for t in trajectories if t.success]
        
        return {
            'total_count': len(trajectories),
            'successful_count': len(successful),
            'success_rate': len(successful) / len(trajectories),
            'avg_synthesis_time': sum(t.synthesis_time for t in trajectories) / len(trajectories),
            'avg_retrievals': sum(t.total_retrievals for t in successful) / len(successful) if successful else 0,
            'avg_steps': sum(len(t.trajectory) for t in successful) / len(successful) if successful else 0,
            'avg_reward': sum(t.reward for t in successful) / len(successful) if successful else 0,
            'retrieval_distribution': self._get_retrieval_distribution(successful),
            'step_distribution': self._get_step_distribution(successful)
        }
    
    def _get_retrieval_distribution(self, trajectories: List[SynthesizedTrajectory]) -> Dict[str, int]:
        """검색 횟수 분포"""
        distribution = {}
        for trajectory in trajectories:
            count = trajectory.total_retrievals
            distribution[str(count)] = distribution.get(str(count), 0) + 1
        return distribution
    
    def _get_step_distribution(self, trajectories: List[SynthesizedTrajectory]) -> Dict[str, int]:
        """스텝 수 분포"""
        distribution = {}
        for trajectory in trajectories:
            count = len(trajectory.trajectory)
            distribution[str(count)] = distribution.get(str(count), 0) + 1
        return distribution