# DeepRAG 로깅 시스템 완전 재설계 명세서

## 1. 현재 로깅 시스템의 문제점

### 1.1 구조적 문제
- **무계획적 로깅**: 각 파일마다 제멋대로 logger.info() 남발
- **중복 정보**: 같은 정보를 여러 계층에서 반복 출력
- **컨텍스트 부재**: 로그만 보고는 전체 흐름 파악 불가
- **디버깅 불가**: 문제 발생 시 원인 추적 경로가 없음
- **성능 저하**: 불필요한 문자열 포맷팅과 I/O 오버헤드

### 1.2 사용성 문제
- **정보 과부하**: 터미널이 의미없는 로그로 도배됨
- **핵심 누락**: 진짜 중요한 정보는 잡음에 묻힘
- **일관성 부족**: 로그 포맷이 파일마다 제각각
- **추적 불가**: 하나의 요청이 여러 컴포넌트를 거치며 연결고리 없음

### 1.3 유지보수 문제
- **하드코딩**: 로그 메시지가 코드 곳곳에 하드코딩됨
- **설정 불가**: 로그 레벨이나 출력 대상 동적 변경 불가
- **확장 불가**: 새로운 로깅 요구사항 대응 어려움
- **테스트 방해**: 테스트 실행 시에도 불필요한 출력

## 2. 새로운 로깅 아키텍처 설계 원칙

### 2.1 설계 철학
1. **Structured Logging**: 구조화된 데이터로 로깅
2. **Contextual**: 실행 컨텍스트 정보 포함
3. **Hierarchical**: 계층적 로그 레벨 관리
4. **Traceable**: 요청별 추적 가능한 ID 시스템
5. **Configurable**: 런타임 설정 변경 가능
6. **Performance**: 최소 오버헤드

### 2.2 핵심 컴포넌트
```
LoggingManager
├── RequestTracker (요청별 추적)
├── ContextManager (실행 컨텍스트)
├── OutputFormatter (출력 포맷팅)
├── LevelController (레벨 제어)
└── MetricsCollector (성능 메트릭)
```

## 3. 로깅 레벨 체계

### 3.1 레벨 정의
```python
class LogLevel(Enum):
    SILENT = 0      # 아무것도 출력하지 않음
    CRITICAL = 10   # 시스템 치명적 오류
    ERROR = 20      # 처리 불가능한 오류
    WARNING = 30    # 주의 필요한 상황
    PROGRESS = 40   # 진행 상황 (사용자 피드백)
    INFO = 50       # 일반 정보
    DEBUG = 60      # 디버깅 정보
    TRACE = 70      # 상세 추적 정보
```

### 3.2 기본 운영 모드
- **Production Mode**: PROGRESS 레벨 (진행률만 표시)
- **Development Mode**: INFO 레벨 (개발 시 필요한 정보)
- **Debug Mode**: DEBUG 레벨 (문제 해결용)
- **Trace Mode**: TRACE 레벨 (완전한 추적)

## 4. 컨텍스트별 로깅 전략

### 4.1 BTS (Binary Tree Search) 로깅
```python
# 요청 시작
REQUEST_ID = generate_request_id()
log.progress(f"[{REQUEST_ID}] BTS 시작", {
    "question": question,
    "max_steps": max_steps,
    "expected_answer": expected_answer
})

# 중요 이벤트만 로깅
log.info(f"[{REQUEST_ID}] 정답 발견", {
    "step": current_step,
    "retrieval_count": retrieval_count,
    "answer": generated_answer
})

# 최종 결과
log.progress(f"[{REQUEST_ID}] BTS 완료", {
    "success": True,
    "total_time": elapsed_time,
    "final_answer": final_answer
})
```

### 4.2 LLM 호출 로깅
```python
# LLM 호출 시작
log.debug(f"[{REQUEST_ID}] LLM 호출", {
    "function": "generate_subquestion",
    "input_length": len(prompt),
    "max_tokens": max_tokens
})

# LLM 응답
log.debug(f"[{REQUEST_ID}] LLM 응답", {
    "function": "generate_subquestion", 
    "output": response[:100] + "..." if len(response) > 100 else response,
    "tokens_used": tokens_used,
    "inference_time": inference_time
})
```

### 4.3 데이터 처리 로깅
```python
# 배치 처리
log.progress(f"데이터 합성 진행", {
    "completed": completed_count,
    "total": total_count,
    "success_rate": success_rate,
    "eta": estimated_time
})

# 오류 발생
log.error(f"[{REQUEST_ID}] 처리 실패", {
    "error_type": type(e).__name__,
    "error_message": str(e),
    "input_data": input_data,
    "stack_trace": traceback.format_exc()
})
```

## 5. 로깅 구현 아키텍처

### 5.1 중앙 로깅 매니저
```python
class DeepRAGLogger:
    def __init__(self):
        self.level = LogLevel.PROGRESS
        self.formatters = {}
        self.outputs = []
        self.context_stack = []
        self.request_tracker = RequestTracker()
        
    def set_level(self, level: LogLevel):
        """런타임 로그 레벨 변경"""
        self.level = level
        
    def set_mode(self, mode: str):
        """운영 모드 설정 (production/development/debug)"""
        mode_levels = {
            'production': LogLevel.PROGRESS,
            'development': LogLevel.INFO, 
            'debug': LogLevel.DEBUG,
            'trace': LogLevel.TRACE,
            'silent': LogLevel.SILENT
        }
        self.level = mode_levels.get(mode, LogLevel.INFO)
        
    def with_context(self, **kwargs):
        """컨텍스트 정보 추가"""
        return ContextualLogger(self, kwargs)
        
    def progress(self, message: str, data: dict = None):
        """진행 상황 로깅 (사용자 피드백)"""
        if self.level >= LogLevel.PROGRESS:
            self._emit(LogLevel.PROGRESS, message, data)
            
    def info(self, message: str, data: dict = None):
        """일반 정보 로깅"""
        if self.level >= LogLevel.INFO:
            self._emit(LogLevel.INFO, message, data)
            
    def debug(self, message: str, data: dict = None):
        """디버깅 정보 로깅"""
        if self.level >= LogLevel.DEBUG:
            self._emit(LogLevel.DEBUG, message, data)
            
    def error(self, message: str, data: dict = None):
        """오류 로깅 (항상 출력)"""
        self._emit(LogLevel.ERROR, message, data)
        
    def _emit(self, level: LogLevel, message: str, data: dict):
        """실제 로그 출력"""
        log_entry = LogEntry(
            timestamp=datetime.now(),
            level=level,
            message=message,
            data=data or {},
            context=self._get_current_context(),
            request_id=self.request_tracker.current_request_id
        )
        
        for output in self.outputs:
            output.write(log_entry)
```

### 5.2 컨텍스트 관리
```python
class ContextualLogger:
    def __init__(self, logger: DeepRAGLogger, context: dict):
        self.logger = logger
        self.context = context
        
    def __enter__(self):
        self.logger.context_stack.append(self.context)
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.context_stack.pop()
        
    def progress(self, message: str, data: dict = None):
        merged_data = {**self.context, **(data or {})}
        self.logger.progress(message, merged_data)
```

### 5.3 요청 추적
```python
class RequestTracker:
    def __init__(self):
        self.current_request_id = None
        self.request_data = {}
        
    def start_request(self, question: str, expected_answer: str = None):
        """새 요청 시작"""
        self.current_request_id = f"req_{int(time.time())}_{random.randint(1000, 9999)}"
        self.request_data[self.current_request_id] = {
            'question': question,
            'expected_answer': expected_answer,
            'start_time': time.time(),
            'events': []
        }
        return self.current_request_id
        
    def end_request(self, success: bool, final_answer: str = None):
        """요청 종료"""
        if self.current_request_id:
            data = self.request_data[self.current_request_id]
            data.update({
                'success': success,
                'final_answer': final_answer,
                'end_time': time.time(),
                'duration': time.time() - data['start_time']
            })
```

## 6. 출력 포맷 전략

### 6.1 사용자 친화적 출력 (PROGRESS 레벨)
```
[2025-08-25 14:30:15] 🤖 DeepRAG 시작: "베이비 부머 가운데 2011년에 성년이 되지 않은 자녀를 둔 비율은 얼마나 됐지"

[2025-08-25 14:30:18] 🔍 검색 1/3 완료 
[2025-08-25 14:30:22] 🔍 검색 2/3 완료
[2025-08-25 14:30:25] 🔍 검색 3/3 완료 - 답안 발견!

[2025-08-25 14:30:26] ✅ 완료 (11초): "38.3%"
```

### 6.2 개발자 출력 (INFO 레벨)  
```
[2025-08-25 14:30:15] [req_1234] BTS 시작
  ├─ 질문: "베이비 부머 가운데 2011년에 성년이 되지 않은 자녀를 둔 비율은 얼마나 됐지"
  ├─ 최대 스텝: 3
  └─ 정답: "38.3%"

[2025-08-25 14:30:18] [req_1234] 검색 단계 1
  ├─ 서브쿼리: "2011년 베이비 부머 18세 미만 자녀 보유 비율"  
  ├─ 검색된 문서: 1개
  └─ 중간 답변: "38.3%입니다"

[2025-08-25 14:30:19] [req_1234] 종료 판단: True
  └─ 이유: 구체적 비율 발견

[2025-08-25 14:30:26] [req_1234] ✅ 성공 완료
  ├─ 최종 답변: "38.3%"  
  ├─ 총 시간: 11초
  ├─ 검색 횟수: 1회
  └─ 스텝 수: 2개
```

### 6.3 디버깅 출력 (DEBUG 레벨)
```
[2025-08-25 14:30:15] [req_1234] [BTS] 시작
  context: {"question": "베이비 부머...", "max_steps": 3}

[2025-08-25 14:30:16] [req_1234] [LLM] generate_subquestion 호출
  input_tokens: 45, max_tokens: 24, temperature: 0.2

[2025-08-25 14:30:17] [req_1234] [LLM] generate_subquestion 응답  
  output: "2011년 베이비 부머 18세 미만 자녀 보유 비율"
  output_tokens: 12, inference_time: 0.8s

[2025-08-25 14:30:18] [req_1234] [Retrieval] retrieve_next_chunk 호출
  query: "2011년 베이비 부머 18세 미만 자녀 보유 비율"
  path_history: [("원본질문", ""), ("서브쿼리1", "")]
  
[2025-08-25 14:30:18] [req_1234] [Retrieval] 컨텍스트 제공
  chunk_index: 0, chunk_length: 1247자
  content_preview: "베이비 부머(Baby Boomer)란 전쟁이나..."
```

## 7. 컴포넌트별 로깅 전략

### 7.1 BinaryTreeSearch 클래스
```python
class BinaryTreeSearch:
    def __init__(self, ...):
        self.logger = get_logger("BTS")
        
    def search(self, x: str, gold_answer: str) -> Optional[Trajectory]:
        request_id = self.logger.start_request(x, gold_answer)
        
        with self.logger.with_context(component="BTS", request_id=request_id):
            self.logger.progress("검색 시작", {
                "question": x,
                "max_steps": self.T_max
            })
            
            try:
                result = self._execute_search(x, gold_answer)
                
                if result:
                    self.logger.progress("검색 성공", {
                        "answer": result.final_answer,
                        "steps": len(result.steps),
                        "retrievals": result.total_retrievals
                    })
                else:
                    self.logger.error("검색 실패", {
                        "reason": "정답 경로 미발견"
                    })
                    
                return result
                
            except Exception as e:
                self.logger.error("검색 중 오류", {
                    "error": str(e),
                    "question": x
                })
                raise
```

### 7.2 LLMModel 클래스  
```python
class LLMModel:
    def __init__(self, ...):
        self.logger = get_logger("LLM")
        
    def generate_subquestion(self, h: List) -> str:
        with self.logger.with_context(function="generate_subquestion"):
            self.logger.debug("서브쿼리 생성 시작", {
                "history_length": len(h),
                "context_preview": str(h)[:100]
            })
            
            response = self._generate_text(prompt, max_tokens=24)
            
            self.logger.debug("서브쿼리 생성 완료", {
                "output": response,
                "tokens": len(response.split())
            })
            
            return response
```

### 7.3 GoldContextRetriever 클래스
```python
class GoldContextRetriever:
    def __init__(self, ...):
        self.logger = get_logger("Retrieval")
        
    def retrieve_next_chunk(self, query: str, h: List = None) -> List[str]:
        # 경로에서 검색 횟수 계산
        retrieve_count = self._count_retrievals_in_path(h)
        
        self.logger.debug("컨텍스트 검색", {
            "query": query,
            "retrieve_count": retrieve_count,
            "total_chunks": len(self.progressive_contexts)
        })
        
        if retrieve_count >= len(self.progressive_contexts):
            self.logger.info("더 이상 컨텍스트 없음", {
                "requested_count": retrieve_count,
                "available_chunks": len(self.progressive_contexts)
            })
            return ["더 이상 검색할 정보가 없습니다."]
            
        chunk = self.progressive_contexts[retrieve_count]
        
        self.logger.info("컨텍스트 제공", {
            "chunk_index": retrieve_count + 1,
            "chunk_length": len(chunk),
            "preview": chunk[:100] + "..." if len(chunk) > 100 else chunk
        })
        
        return [f"검색된 문서 {retrieve_count + 1}: {chunk}"]
```

## 8. 설정 시스템

### 8.1 설정 파일 (logging_config.yaml)
```yaml
logging:
  # 기본 설정
  default_level: "progress"
  
  # 모드별 설정
  modes:
    production:
      level: "progress"
      outputs: ["console"]
      format: "user_friendly"
      
    development:
      level: "info"
      outputs: ["console", "file"]
      format: "structured"
      
    debug:
      level: "debug"
      outputs: ["console", "file"]
      format: "detailed"
      
    trace:
      level: "trace"
      outputs: ["console", "file"]  
      format: "full"
      
  # 컴포넌트별 설정
  components:
    BTS:
      level: "info"
      rate_limit: 10  # 초당 로그 수 제한
      
    LLM:
      level: "debug"
      log_prompts: false  # 프롬프트 로깅 여부
      
    Retrieval:
      level: "info"
      log_content: false  # 검색 내용 로깅 여부
      
  # 출력 대상
  outputs:
    console:
      enabled: true
      format: "user_friendly"
      
    file:
      enabled: true
      path: "logs/deeprag_{date}.log"
      format: "json"
      rotation: "daily"
      
    metrics:
      enabled: true
      path: "logs/metrics.json"
      interval: 60  # 초
```

### 8.2 런타임 제어
```python
# 환경 변수로 제어
DEEPRAG_LOG_LEVEL=debug python run_synthesis.py

# 코드에서 동적 제어
logger = DeepRAGLogger()
logger.set_mode("debug")  # 런타임에 모드 변경

# 컴포넌트별 세밀 제어
logger.set_component_level("LLM", LogLevel.TRACE)
logger.set_component_level("BTS", LogLevel.INFO)
```

## 9. 성능 및 메트릭

### 9.1 성능 메트릭 자동 수집
```python
class MetricsCollector:
    def __init__(self):
        self.metrics = defaultdict(list)
        
    def record_llm_call(self, function: str, input_tokens: int, 
                       output_tokens: int, duration: float):
        """LLM 호출 메트릭 기록"""
        self.metrics['llm_calls'].append({
            'timestamp': time.time(),
            'function': function,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'duration': duration,
            'tokens_per_second': output_tokens / duration
        })
        
    def record_bts_completion(self, success: bool, steps: int, 
                             retrievals: int, duration: float):
        """BTS 완료 메트릭 기록"""
        self.metrics['bts_completions'].append({
            'timestamp': time.time(),
            'success': success,
            'steps': steps,
            'retrievals': retrievals,
            'duration': duration
        })
        
    def get_summary(self) -> dict:
        """성능 요약 반환"""
        return {
            'total_requests': len(self.metrics['bts_completions']),
            'success_rate': sum(1 for x in self.metrics['bts_completions'] 
                               if x['success']) / len(self.metrics['bts_completions']),
            'avg_duration': np.mean([x['duration'] for x in self.metrics['bts_completions']]),
            'avg_tokens_per_sec': np.mean([x['tokens_per_second'] 
                                          for x in self.metrics['llm_calls']])
        }
```

### 9.2 자동 성능 리포트
```
[2025-08-25 14:35:00] 📊 성능 리포트 (지난 5분)
  ├─ 처리된 요청: 47개
  ├─ 성공률: 89.4%
  ├─ 평균 응답시간: 12.3초  
  ├─ 평균 토큰/초: 45.2
  └─ 평균 검색 횟수: 1.8회
```

## 10. 에러 처리 및 복구

### 10.1 구조화된 에러 로깅
```python
class ErrorHandler:
    def __init__(self, logger: DeepRAGLogger):
        self.logger = logger
        
    def handle_llm_error(self, e: Exception, context: dict):
        """LLM 관련 에러 처리"""
        error_info = {
            'error_type': type(e).__name__,
            'error_message': str(e),
            'context': context,
            'recovery_attempted': False
        }
        
        # 복구 시도
        if isinstance(e, TokenLimitExceeded):
            error_info['recovery_attempted'] = True
            error_info['recovery_action'] = 'reduce_context_length'
            
        elif isinstance(e, ModelLoadError):
            error_info['recovery_attempted'] = True
            error_info['recovery_action'] = 'fallback_to_cpu'
            
        self.logger.error("LLM 오류 발생", error_info)
        
        return error_info
```

## 11. 테스트 및 검증

### 11.1 로깅 테스트
```python
class LoggingTestSuite:
    def test_level_filtering(self):
        """로그 레벨 필터링 테스트"""
        logger = DeepRAGLogger()
        logger.set_level(LogLevel.INFO)
        
        with mock.patch.object(logger, '_emit') as mock_emit:
            logger.debug("debug message")  # 출력되지 않음
            logger.info("info message")    # 출력됨
            
            assert mock_emit.call_count == 1
            
    def test_context_propagation(self):
        """컨텍스트 전파 테스트"""
        logger = DeepRAGLogger()
        
        with logger.with_context(request_id="test_123"):
            with mock.patch.object(logger, '_emit') as mock_emit:
                logger.info("test message")
                
                call_args = mock_emit.call_args[0]
                assert call_args[2]['request_id'] == "test_123"
```

## 12. 마이그레이션 계획

### 12.1 단계적 적용
1. **Phase 1**: 새 로깅 시스템 구현 및 기본 테스트
2. **Phase 2**: BTS 컴포넌트에 적용
3. **Phase 3**: LLM 컴포넌트에 적용  
4. **Phase 4**: 나머지 컴포넌트에 적용
5. **Phase 5**: 기존 로깅 완전 제거

### 12.2 호환성 유지
```python
# 기존 코드 호환성을 위한 래퍼
def legacy_logger_info(message: str):
    """기존 logger.info 호환성 래퍼"""
    get_logger().info(message)
    
# 점진적 마이그레이션
logger.info = legacy_logger_info  # 임시 호환
```

## 13. 모니터링 및 알림

### 13.1 실시간 모니터링
- 에러율이 10% 초과 시 알림
- 평균 응답시간이 30초 초과 시 경고
- GPU 메모리 사용률 90% 초과 시 알림
- 성공률이 80% 미만 시 알림

### 13.2 일일 리포트
```
DeepRAG 일일 성능 리포트 - 2025.08.25

📊 전체 통계:
  ├─ 총 요청: 1,247개
  ├─ 성공률: 91.2%
  ├─ 평균 응답시간: 14.2초
  └─ 총 처리 시간: 4시간 52분

🔍 검색 패턴:
  ├─ 평균 검색 횟수: 1.9회
  ├─ 1회 검색으로 해결: 67.3%  
  ├─ 2회 검색으로 해결: 28.1%
  └─ 3회 검색 필요: 4.6%

⚠️  주요 이슈:
  ├─ GPU 메모리 부족: 3건
  ├─ 네트워크 타임아웃: 1건
  └─ 모델 로딩 실패: 0건

💡 개선 권장사항:
  └─ GPU 메모리 최적화 검토 필요
```

이러한 로깅 시스템으로 재설계하면:
1. **명확한 정보 제공**: 사용자는 진행 상황만, 개발자는 필요한 디버깅 정보만
2. **추적 가능**: 요청별 완전한 추적 경로 제공
3. **성능 최적화**: 불필요한 로깅 오버헤드 제거
4. **운영 친화**: 문제 발생 시 신속한 원인 파악 가능
5. **확장 가능**: 새로운 요구사항에 유연하게 대응

현재 혼란스러운 로깅을 이 설계로 교체하면 개발과 운영 모든 면에서 큰 개선을 얻을 수 있습니다.