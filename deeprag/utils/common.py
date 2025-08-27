"""
Common utility functions
"""

import json
import logging
import os
import random
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
import numpy as np
import torch

def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """로깅 설정"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
            *([logging.FileHandler(log_file)] if log_file else [])
        ]
    )

def set_seed(seed: int = 42):
    """시드 설정"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_json(data: Any, filepath: str, ensure_ascii: bool = False):
    """JSON 파일 저장"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=2)

def load_json(filepath: str) -> Any:
    """JSON 파일 로드 (UTF-8 BOM 지원)"""
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        return json.load(f)

def save_jsonl(data: List[Dict], filepath: str):
    """JSONL 파일 저장"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def load_jsonl(filepath: str) -> List[Dict]:
    """JSONL 파일 로드"""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def get_timestamp() -> str:
    """현재 시간 문자열 반환"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_directory(path: str):
    """디렉토리 생성"""
    os.makedirs(path, exist_ok=True)

def get_device() -> torch.device:
    """사용 가능한 디바이스 반환"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps") 
    else:
        return torch.device("cpu")

def count_parameters(model: torch.nn.Module) -> int:
    """모델 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def format_number(num: Union[int, float]) -> str:
    """숫자 포맷팅 (K, M, B 단위)"""
    if num >= 1_000_000_000:
        return f"{num/1_000_000_000:.1f}B"
    elif num >= 1_000_000:
        return f"{num/1_000_000:.1f}M"
    elif num >= 1_000:
        return f"{num/1_000:.1f}K"
    else:
        return str(num)

class Timer:
    """실행 시간 측정"""
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        self.start_time = datetime.now()
        return self
    
    def stop(self):
        self.end_time = datetime.now()
        return self
    
    def elapsed(self) -> float:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0
    
    def __enter__(self):
        return self.start()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

def batch_iterator(data: List, batch_size: int):
    """배치 이터레이터"""
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]

def flatten_list(nested_list: List[List]) -> List:
    """중첩 리스트 평면화"""
    return [item for sublist in nested_list for item in sublist]

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """안전한 나눗셈"""
    return numerator / denominator if denominator != 0 else default