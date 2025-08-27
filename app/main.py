"""
FastAPI application for ValuWiki RAG backend.
Provides OpenAI-compatible endpoints with citation support.
"""

import logging
import time
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
from pathlib import Path
import os

from fastapi import (
    FastAPI, 
    HTTPException, 
    status, 
    UploadFile, 
    File,
    Request,
    Path as FastAPIPath
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.dependencies import (
    SettingsDep, 
    RAGServiceDep, 
    SavedFileDep, 
    FileCleanup,
    cleanup_service_resources
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Pydantic models for API requests/responses
class ChatMessage(BaseModel):
    """Chat message model."""
    role: str = Field(..., description="Role of the message sender")
    content: str = Field(..., description="Message content")


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""
    model_config = {"arbitrary_types_allowed": True}
    
    model: Optional[str] = Field(default="qwen2.5-vl", description="Model to use")
    messages: List[ChatMessage] = Field(..., description="List of chat messages")
    temperature: Optional[float] = Field(default=0.1, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: Optional[int] = Field(default=1000, ge=1, le=4000, description="Maximum tokens to generate")
    stream: Optional[bool] = Field(default=False, description="Whether to stream responses")
    include_citations: Optional[bool] = Field(default=True, description="Whether to include citations")


class Citation(BaseModel):
    """Citation information."""
    citation_number: int = Field(..., description="Citation reference number")
    text_snippet: str = Field(..., description="Relevant text snippet")
    score: Optional[float] = Field(None, description="Relevance score")
    source_metadata: Dict[str, Any] = Field(..., description="Source document metadata")


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response with citations."""
    model_config = {"arbitrary_types_allowed": True}
    
    id: str = Field(..., description="Response ID")
    object: str = Field(default="chat.completion", description="Object type")
    created: int = Field(..., description="Creation timestamp")
    model: str = Field(..., description="Model used")
    choices: List[Dict[str, Any]] = Field(..., description="Response choices")
    usage: Dict[str, int] = Field(..., description="Token usage information")
    citations: Optional[List[Citation]] = Field(None, description="Source citations")
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")


class IngestResponse(BaseModel):
    """Response for document ingestion."""
    success: bool = Field(..., description="Whether ingestion was successful")
    filename: str = Field(..., description="Name of the processed file")
    chunks_created: Optional[int] = Field(None, description="Number of chunks created")
    pages_processed: Optional[int] = Field(None, description="Number of pages processed")
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")
    file_hash: Optional[str] = Field(None, description="File hash for deduplication")
    error: Optional[str] = Field(None, description="Error message if failed")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Overall health status")
    rag_service: str = Field(..., description="RAG service status")
    vector_store: Dict[str, Any] = Field(..., description="Vector store health")
    timestamp: str = Field(..., description="Health check timestamp")


# Application lifecycle management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management."""
    # Startup
    logger.info("Starting ValuWiki RAG Backend")
    yield
    
    # Shutdown
    logger.info("Shutting down ValuWiki RAG Backend")
    await cleanup_service_resources()


# Initialize FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="RAG application backend with citation support and OpenAI-compatible API",
    lifespan=lifespan,
    debug=settings.debug
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Middleware for request logging and timing
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log requests and add processing time header."""
    start_time = time.time()
    
    # Log request
    logger.info(f"Request: {request.method} {request.url}")
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    
    # Log response
    logger.info(f"Response: {response.status_code} in {process_time:.4f}s")
    
    return response


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with consistent formatting."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.detail,
                "type": "http_exception",
                "code": exc.status_code
            }
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "Internal server error",
                "type": "internal_error",
                "code": 500
            }
        }
    )


# API Routes

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with basic information."""
    return {
        "message": "ValuWiki RAG Backend",
        "version": settings.app_version,
        "status": "running"
    }


@app.get("/v1/health", response_model=HealthResponse)
async def health_check(rag_service: RAGServiceDep):
    """
    Health check endpoint.
    Returns the status of all system components.
    """
    try:
        health_status = await rag_service.health_check()
        return HealthResponse(**health_status)
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Health check failed"
        )


@app.post("/v1/ingest", response_model=IngestResponse)
async def ingest_document(
    file_path: SavedFileDep,
    rag_service: RAGServiceDep
):
    """
    Ingest a PDF document into the RAG system.
    Processes the document and adds it to the vector store.
    """
    try:
        with FileCleanup(file_path):
            result = await rag_service.ingest_pdf(file_path)
            return IngestResponse(**result)
            
    except Exception as e:
        logger.error(f"Document ingestion failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {str(e)}"
        )


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    rag_service: RAGServiceDep
):
    """
    OpenAI-compatible chat completions endpoint with citation support.
    Processes the chat messages and returns a response with source citations.
    """
    try:
        start_time = time.time()
        
        # Extract the user's question from messages
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if not user_messages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No user message found"
            )
        
        # Use the last user message as the query
        query = user_messages[-1].content
        
        # Query the RAG system
        result = await rag_service.query_with_citations(
            query=query,
            include_sources=request.include_citations
        )
        
        # Convert citations to response format
        citations = []
        if request.include_citations and result.citations:
            citations = [
                Citation(**citation) for citation in result.citations
            ]
        
        # Create OpenAI-compatible response
        response = ChatCompletionResponse(
            id=f"chatcmpl-{int(time.time())}",
            created=int(time.time()),
            model=request.model,
            choices=[
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": result.answer
                    },
                    "finish_reason": "stop"
                }
            ],
            usage={
                "prompt_tokens": len(query.split()),  # Approximate
                "completion_tokens": len(result.answer.split()),  # Approximate
                "total_tokens": len(query.split()) + len(result.answer.split())
            },
            citations=citations if citations else None,
            processing_time=result.processing_time
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat completion failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat completion failed: {str(e)}"
        )


@app.get("/v1/models")
async def list_models(settings: SettingsDep):
    """
    List available models (OpenAI-compatible endpoint).
    Returns the configured LLM model.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": settings.llm_model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
                "permission": [],
                "root": settings.llm_model_name,
                "parent": None
            }
        ]
    }


@app.get("/v1/stats")
async def get_stats(rag_service: RAGServiceDep):
    """
    Get system statistics and metrics.
    Returns information about the indexed documents and system status.
    """
    try:
        stats = await rag_service.get_index_stats()
        return stats
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve system statistics"
        )


@app.delete("/v1/documents/{file_hash}")
async def delete_document(
    rag_service: RAGServiceDep,
    file_hash: str = FastAPIPath(..., description="SHA-256 hash of the document to delete")
):
    """
    Delete a document from the vector store by file hash.
    """
    try:
        result = await rag_service.delete_document(file_hash)
        return result
    except Exception as e:
        logger.error(f"Document deletion failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document deletion failed: {str(e)}"
        )


@app.get("/v1/documents")
async def list_documents(rag_service: RAGServiceDep):
    """
    List all indexed documents.
    """
    try:
        result = await rag_service.list_indexed_documents()
        return result
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list documents: {str(e)}"
        )


@app.get("/api/pdf/{filename:path}")
async def serve_pdf(filename: str = FastAPIPath(...)):
    """
    Serve PDF files for citation viewing.
    Returns the PDF file for display in browser with page fragment support.
    """
    try:
        # Define the upload directory where PDFs are stored
        # This should match where you store uploaded PDFs
        pdf_directory = Path("uploads")  # Adjust this path as needed
        file_path = pdf_directory / filename
        
        # Security check: ensure the file is within the allowed directory
        if not file_path.resolve().is_relative_to(pdf_directory.resolve()):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied"
            )
        
        # Check if file exists
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PDF file not found"
            )
        
        # Check if it's actually a PDF
        if not filename.lower().endswith('.pdf'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are supported"
            )
        
        # Return the PDF file
        return FileResponse(
            path=str(file_path),
            media_type="application/pdf",
            filename=filename,
            headers={
                "Content-Disposition": f"inline; filename={filename}",
                "Cache-Control": "public, max-age=3600"  # Cache for 1 hour
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving PDF {filename}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error serving PDF file"
        )


# Additional utility endpoints

@app.post("/v1/validate")
async def validate_document(file: UploadFile = File(...)):
    """
    Validate a document without ingesting it.
    Checks if the file can be processed by the system.
    """
    try:
        from app.services.pdf_processor import PDFProcessor
        from llama_index.embeddings.openai import OpenAIEmbedding
        
        # Create temporary processor for validation
        embedding_model = OpenAIEmbedding(
            api_base=settings.openai_api_base,
            api_key=settings.openai_api_key,
            model=settings.embedding_model_name
        )
        
        processor = PDFProcessor(settings, embedding_model)
        
        # Save file temporarily for validation
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        try:
            # Path already imported at top
            result = await processor.validate_pdf(Path(tmp_path))
            return result
        finally:
            Path(tmp_path).unlink(missing_ok=True)
            
    except Exception as e:
        logger.error(f"Document validation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document validation failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info"
    )