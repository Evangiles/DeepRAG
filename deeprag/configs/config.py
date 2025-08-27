"""
DeepRAG Paper-Faithful Configuration
논문 충실 구현을 위한 설정 관리
"""

import yaml
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

from .paper_settings import DeepRAGSettings, DEFAULT_SETTINGS

@dataclass
class DataConfig:
    """데이터 관련 설정"""
    qa_dataset_path: str = "deeprag/151.금융,_법률_문서_기계독해_데이터_2/01-1.정식개방데이터/Training/02.라벨링데이터/TL_multiple_choice.json"
    vectordb_path: str = "vectordb/unified/"
    embedding_model_name: str = "BAAI/bge-m3"
@dataclass
class ModelConfig:
    """모델 관련 설정"""
    base_model: str = "Qwen/Qwen2.5-32B-Instruct"  # 논문 실험에서 사용
    device: str = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.7
    do_sample: bool = True
    
    # vLLM 4GPU 병렬 설정 (80GB 총 메모리) - V0 엔진 최적화
    gpu_memory_utilization: float = 0.85  # 85% 사용 (eager mode)
    max_model_len: int = 2048             # 컨텍스트 복구
    tensor_parallel_size: int = 4         # 4GPU 텐서 병렬화
    
@dataclass
class BTSConfig:
    """Binary Tree Search 설정"""
    max_steps_T: int = 2              # context 1/2 분할에 맞춤
    auto_tune_budget: bool = True     # BTS 합성 후 p95 기반 재조정
    max_retrieval_per_trajectory: int = 2
    
@dataclass
class RetrievalConfig:
    """검색 관련 설정 (논문 미명시)"""
    top_k: int = 5                    # R(q)에서 가져올 문서 수
    similarity_threshold: float = 0.7  # 최소 유사도
    
@dataclass
class Stage1Config:
    """Stage I: Imitation Learning 설정"""
    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    
    # LoRA 설정
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    
@dataclass
class Stage2Config:
    """Stage II: Chain of Calibration 설정"""
    beta: float = 0.1                 # 논문 미명시, 0.05~0.2 스윕 권장
    beta_sweep: Tuple[float, ...] = (0.05, 0.1, 0.2)  # 자동 스윕용
    ref_model: str = "stage1_il"      # π_ref = Stage-I 모델
    learning_rate: float = 1e-5       # CoC는 더 낮은 LR
    batch_size: int = 2
    gradient_accumulation_steps: int = 16
    num_epochs: int = 1
    
@dataclass
class AnswerValidationConfig:
    """정답 판정 설정 (IsEqual 구현)"""
    exact_match_tolerance: float = 0.1      # 숫자 답변 절대 오차
    relative_error_tolerance: float = 0.005  # 상대 오차 (0.5%)
    
@dataclass
class LoggingConfig:
    """로깅 및 저장 설정"""
    log_level: str = "INFO"
    save_steps: int = 100
    eval_steps: int = 500
    output_dir: str = "./output"
    run_name: str = "deeprag_paper_faithful"
    
@dataclass
class OptimizationConfig:
    """하드웨어 최적화 설정"""
    fp16: bool = True
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 4

@dataclass
class DeepRAGConfig:
    """전체 설정 (논문 충실)"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    bts: BTSConfig = field(default_factory=BTSConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    stage1_il: Stage1Config = field(default_factory=Stage1Config)
    stage2_coc: Stage2Config = field(default_factory=Stage2Config)
    answer_validation: AnswerValidationConfig = field(default_factory=AnswerValidationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    
    # 논문 설정 통합
    paper_settings: DeepRAGSettings = field(default_factory=lambda: DEFAULT_SETTINGS)
    
    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'bts': self.bts.__dict__,
            'retrieval': self.retrieval.__dict__,
            'stage1_il': self.stage1_il.__dict__,
            'stage2_coc': self.stage2_coc.__dict__,
            'answer_validation': self.answer_validation.__dict__,
            'logging': self.logging.__dict__,
            'optimization': self.optimization.__dict__
        }
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'DeepRAGConfig':
        """YAML 파일에서 설정 로드"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'DeepRAGConfig':
        """딕셔너리에서 생성"""
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            model=ModelConfig(**config_dict.get('model', {})),
            bts=BTSConfig(**config_dict.get('bts', {})),
            retrieval=RetrievalConfig(**config_dict.get('retrieval', {})),
            stage1_il=Stage1Config(**config_dict.get('stage1_il', {})),
            stage2_coc=Stage2Config(**config_dict.get('stage2_coc', {})),
            answer_validation=AnswerValidationConfig(**config_dict.get('answer_validation', {})),
            logging=LoggingConfig(**config_dict.get('logging', {})),
            optimization=OptimizationConfig(**config_dict.get('optimization', {}))
        )
    
    def save_yaml(self, yaml_path: str):
        """YAML 파일로 저장"""
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)

# 기본 설정
DEFAULT_CONFIG = DeepRAGConfig()

# 설정 로딩 유틸리티
def load_config(config_path: Optional[str] = None) -> DeepRAGConfig:
    """설정 파일 로드 (없으면 기본값)"""
    if config_path and Path(config_path).exists():
        return DeepRAGConfig.from_yaml(config_path)
    return DEFAULT_CONFIG