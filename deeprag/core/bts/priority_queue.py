"""
BTS 우선순위 큐 - DESIGN_SPEC.md §3.2 구현
retrieval count 기준 min-heap
"""

import heapq
import itertools
from typing import List, Tuple, Optional, Any
from ..mdp.structures import Step

class BTS_PriorityQueue:
    """
    DESIGN_SPEC.md §3.2 우선순위 큐 구현
    - min-heap 키: (retrieval_count, len(h), tie_id, h)
    - retrieval count가 가장 적은 경로 우선
    """
    
    def __init__(self):
        self.heap = []
        self.tie_counter = itertools.count()
    
    def push(self, trajectory: List[Any], retrieval_count: int):
        """
        경로를 우선순위 큐에 추가
        
        Args:
            trajectory: 경로 (논문의 h)
            retrieval_count: retrieval 횟수 (r_used)
        """
        length = len(trajectory)
        tie_id = next(self.tie_counter)
        
        # min-heap: (retrieval_count, length, tie_id, trajectory)
        heapq.heappush(self.heap, (retrieval_count, length, tie_id, trajectory))
    
    def pop(self) -> Optional[Tuple[int, List[Any]]]:
        """
        retrieval count가 가장 적은 경로 반환
        
        Returns:
            (retrieval_count, trajectory) 또는 None
        """
        if not self.heap:
            return None
        
        retrieval_count, length, tie_id, trajectory = heapq.heappop(self.heap)
        return retrieval_count, trajectory
    
    def is_empty(self) -> bool:
        """큐가 비었는지 확인"""
        return len(self.heap) == 0
    
    def size(self) -> int:
        """큐 크기 반환"""
        return len(self.heap)
    
    def peek_min_retrievals(self) -> int:
        """가장 적은 retrieval count 반환 (제거하지 않음)"""
        if not self.heap:
            return float('inf')
        return self.heap[0][0]