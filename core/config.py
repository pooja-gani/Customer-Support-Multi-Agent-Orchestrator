"""
Configuration management for Customer Support Squad
"""

import os
from typing import Optional, List
from pydantic import Field, validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # API Keys
    google_api_key: Optional[str] = Field(None, description="Google AI API key")
    groq_api_key: Optional[str] = Field(None, description="Groq API key")
    llm_provider: str = Field("groq", description="LLM provider (groq/google)")
    langsmith_api_key: Optional[str] = Field(None, description="LangSmith API key")
    langsmith_project: str = Field("customer-support-squad", description="LangSmith project name")
    
    # Langfuse
    langfuse_secret_key: Optional[str] = Field(None, description="Langfuse secret key")
    langfuse_public_key: Optional[str] = Field(None, description="Langfuse public key")
    langfuse_host: str = Field("https://cloud.langfuse.com", description="Langfuse host URL")
    
    # Environment
    environment: str = Field("development", description="Environment (development/staging/production)")
    log_level: str = Field("INFO", description="Logging level")
    
    # Model Configuration
    default_model: str = Field("gemini-1.5-flash", description="Default model for general tasks")
    reasoning_model: str = Field("gemini-1.5-pro", description="Model for complex reasoning")
    
    # Cost and Performance Tracking
    enable_cost_tracking: bool = Field(True, description="Enable cost tracking")
    enable_performance_tracking: bool = Field(True, description="Enable performance tracking")
    
    # Memory Configuration
    memory_backend: str = Field("inmemory", description="Memory backend (inmemory/redis)")
    redis_url: Optional[str] = Field(None, description="Redis URL for memory backend")
    
    # Database Configuration
    database_url: Optional[str] = Field(None, description="Database URL")
    
    # FastAPI Configuration
    host: str = Field("0.0.0.0", description="FastAPI host")
    port: int = Field(8000, description="FastAPI port")
    reload: bool = Field(False, description="Enable FastAPI auto-reload")
    
    # Agent Configuration
    max_retry_attempts: int = Field(3, description="Maximum retry attempts for failed operations")
    timeout_seconds: int = Field(30, description="Timeout for agent operations")
    escalation_threshold: float = Field(1000.0, description="Refund amount threshold for escalation")
    
    # RAG Configuration
    embedding_model: str = Field("all-MiniLM-L6-v2", description="Embedding model for RAG")
    chunk_size: int = Field(1000, description="Chunk size for document processing")
    chunk_overlap: int = Field(200, description="Chunk overlap for document processing")
    max_retrieved_docs: int = Field(5, description="Maximum documents to retrieve")
    
    # Safety Configuration
    enable_pii_masking: bool = Field(True, description="Enable PII masking")
    enable_content_filtering: bool = Field(True, description="Enable content filtering")
    
    @validator("log_level")
    def validate_log_level(cls, v):
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        return v.upper()
    
    @validator("environment")
    def validate_environment(cls, v):
        valid_envs = ["development", "staging", "production"]
        if v.lower() not in valid_envs:
            raise ValueError(f"Environment must be one of {valid_envs}")
        return v.lower()
    
    @validator("memory_backend")
    def validate_memory_backend(cls, v):
        valid_backends = ["inmemory", "redis"]
        if v.lower() not in valid_backends:
            raise ValueError(f"Memory backend must be one of {valid_backends}")
        return v.lower()
    
    @property
    def is_production(self) -> bool:
        """Check if running in production"""
        return self.environment == "production"
    
    @property
    def is_development(self) -> bool:
        """Check if running in development"""
        return self.environment == "development"
    
    @property
    def langsmith_enabled(self) -> bool:
        """Check if LangSmith is configured"""
        return bool(self.langsmith_api_key)
    
    @property
    def langfuse_enabled(self) -> bool:
        """Check if Langfuse is configured"""
        return bool(self.langfuse_secret_key and self.langfuse_public_key)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


# Global settings instance
settings = Settings()
