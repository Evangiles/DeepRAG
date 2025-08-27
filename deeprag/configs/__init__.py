"""Paper-Faithful Configuration Module"""

from .config import (
    DataConfig,
    ModelConfig,
    BTSConfig,
    RetrievalConfig, 
    Stage1Config,
    Stage2Config,
    AnswerValidationConfig,
    LoggingConfig,
    OptimizationConfig,
    DeepRAGConfig,
    DEFAULT_CONFIG,
    load_config
)

from .paper_settings import (
    DeepRAGSettings,
    DEFAULT_SETTINGS,
    AnswerValidator,
    BudgetManager,
    CoC_Config
)