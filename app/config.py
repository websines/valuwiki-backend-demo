"""
Configuration settings for the ValuWiki RAG backend application.
Uses Pydantic Settings for environment variable management with validation.
"""

from typing import List, Literal
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class OpenAIConfig(BaseModel):
    """OpenAI-compatible API configuration."""
    model_config = {"arbitrary_types_allowed": True}
    
    api_base: str = Field(default="http://localhost:1234/v1", description="OpenAI-compatible API base URL")
    api_key: str = Field(default="not-needed-for-local", description="API key (not needed for local)")
    llm_model_name: str = Field(default="qwen2.5-vl", description="LLM model name")
    embedding_model_name: str = Field(default="nomic-text-embed", description="Embedding model name")


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""
    model_config = {"arbitrary_types_allowed": True}
    
    type: Literal["pinecone", "chroma"] = Field(default="pinecone", description="Vector store type")
    
    # Pinecone settings
    pinecone_api_key: str = Field(default="your-pinecone-api-key-here", description="Pinecone API key")
    pinecone_index_name: str = Field(default="valuwiki-rag-index", description="Pinecone index name")
    pinecone_region: str = Field(default="us-east-1", description="Pinecone serverless region")
    
    # Chroma settings
    chroma_persist_directory: str = Field(default="./chroma_db", description="Chroma persistence directory")


class RAGConfig(BaseModel):
    """RAG-specific configuration."""
    model_config = {"arbitrary_types_allowed": True}
    
    citation_chunk_size: int = Field(default=512, description="Chunk size for citations")
    citation_chunk_overlap: int = Field(default=20, description="Chunk overlap for citations")
    similarity_top_k: int = Field(default=10, description="Number of similar chunks to retrieve before re-ranking")
    enable_reranking: bool = Field(default=True, description="Enable re-ranking of results")
    rerank_top_k: int = Field(default=5, description="Number of chunks to keep after re-ranking")
    rerank_model: str = Field(default="BAAI/bge-reranker-base", description="Re-ranking model to use")


class FastAPIConfig(BaseModel):
    """FastAPI application configuration."""
    model_config = {"arbitrary_types_allowed": True}
    
    app_name: str = Field(default="ValuWiki RAG Backend", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=True, description="Debug mode")
    host: str = Field(default="0.0.0.0", description="Host to bind to")
    port: int = Field(default=8000, description="Port to bind to")


class CORSConfig(BaseModel):
    """CORS configuration."""
    model_config = {"arbitrary_types_allowed": True}
    
    origins: List[str] = Field(
        default=[
            "http://localhost:3000",
            "http://127.0.0.1:3000", 
            "http://localhost:8080"
        ],
        description="Allowed CORS origins"
    )


class FileUploadConfig(BaseModel):
    """File upload configuration."""
    model_config = {"arbitrary_types_allowed": True}
    
    max_file_size: int = Field(default=50_000_000, description="Maximum file size in bytes (50MB)")
    allowed_file_types: List[str] = Field(default=["pdf"], description="Allowed file types")
    upload_dir: str = Field(default="./uploads", description="Upload directory")


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    Environment variables are automatically loaded and validated.
    Use .env file for local development.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # OpenAI-compatible API settings
    openai_api_base: str = Field(default="http://localhost:1234/v1")
    openai_api_key: str = Field(default="not-needed-for-local")
    llm_model_name: str = Field(default="qwen2.5-vl")
    embedding_model_name: str = Field(default="nomic-text-embed")
    
    # Vector store settings
    vector_store_type: Literal["pinecone", "chroma"] = Field(default="pinecone")
    pinecone_api_key: str = Field(default="your-pinecone-api-key-here")
    pinecone_index_name: str = Field(default="valuwiki-rag-index")
    pinecone_region: str = Field(default="us-east-1")
    chroma_persist_directory: str = Field(default="./chroma_db")
    
    # RAG settings
    citation_chunk_size: int = Field(default=512)
    citation_chunk_overlap: int = Field(default=20)
    similarity_top_k: int = Field(default=10)
    enable_reranking: bool = Field(default=True)
    rerank_top_k: int = Field(default=5)
    rerank_model: str = Field(default="BAAI/bge-reranker-base")
    
    # FastAPI settings
    app_name: str = Field(default="ValuWiki RAG Backend")
    app_version: str = Field(default="1.0.0")
    debug: bool = Field(default=True)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    
    # CORS settings
    cors_origins: List[str] = Field(
        default=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8080"
        ]
    )
    
    # File upload settings
    max_file_size: int = Field(default=50_000_000)
    allowed_file_types: List[str] = Field(default=["pdf"])
    upload_dir: str = Field(default="./uploads")
    
    @property
    def openai_config(self) -> OpenAIConfig:
        """Get OpenAI configuration."""
        return OpenAIConfig(
            api_base=self.openai_api_base,
            api_key=self.openai_api_key,
            llm_model_name=self.llm_model_name,
            embedding_model_name=self.embedding_model_name
        )
    
    @property
    def vector_store_config(self) -> VectorStoreConfig:
        """Get vector store configuration."""
        return VectorStoreConfig(
            type=self.vector_store_type,
            pinecone_api_key=self.pinecone_api_key,
            pinecone_index_name=self.pinecone_index_name,
            pinecone_region=self.pinecone_region,
            chroma_persist_directory=self.chroma_persist_directory
        )
    
    @property
    def rag_config(self) -> RAGConfig:
        """Get RAG configuration."""
        return RAGConfig(
            citation_chunk_size=self.citation_chunk_size,
            citation_chunk_overlap=self.citation_chunk_overlap,
            similarity_top_k=self.similarity_top_k,
            enable_reranking=self.enable_reranking,
            rerank_top_k=self.rerank_top_k,
            rerank_model=self.rerank_model
        )
    
    @property
    def fastapi_config(self) -> FastAPIConfig:
        """Get FastAPI configuration."""
        return FastAPIConfig(
            app_name=self.app_name,
            app_version=self.app_version,
            debug=self.debug,
            host=self.host,
            port=self.port
        )
    
    @property
    def cors_config(self) -> CORSConfig:
        """Get CORS configuration."""
        return CORSConfig(origins=self.cors_origins)
    
    @property
    def file_upload_config(self) -> FileUploadConfig:
        """Get file upload configuration."""
        return FileUploadConfig(
            max_file_size=self.max_file_size,
            allowed_file_types=self.allowed_file_types,
            upload_dir=self.upload_dir
        )


# Global settings instance
settings = Settings()