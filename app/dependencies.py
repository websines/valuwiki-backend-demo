"""
FastAPI dependencies for the ValuWiki RAG backend.
Provides dependency injection for services and configuration.
"""

import logging
from typing import Annotated
from functools import lru_cache

from fastapi import Depends, HTTPException, status, UploadFile
from pathlib import Path
import tempfile
import aiofiles

from app.config import Settings, settings
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


# Global service instances
_rag_service: RAGService = None


@lru_cache()
def get_settings() -> Settings:
    """
    Dependency to get application settings.
    Uses LRU cache to ensure single instance.
    """
    return settings


async def get_rag_service(
    app_settings: Annotated[Settings, Depends(get_settings)]
) -> RAGService:
    """
    Dependency to get RAG service instance.
    Ensures service is initialized before returning.
    """
    global _rag_service
    
    if _rag_service is None:
        _rag_service = RAGService(app_settings)
        await _rag_service.initialize()
        logger.info("RAG service initialized via dependency injection")
    
    return _rag_service


async def validate_file_upload(
    file: UploadFile,
    app_settings: Annotated[Settings, Depends(get_settings)]
) -> UploadFile:
    """
    Dependency to validate uploaded files.
    Checks file type, size, and basic validity.
    """
    try:
        # Check file type
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No filename provided"
            )
        
        file_extension = Path(file.filename).suffix.lower().lstrip('.')
        if file_extension not in app_settings.allowed_file_types:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File type '{file_extension}' not allowed. Allowed types: {app_settings.allowed_file_types}"
            )
        
        # Check content type
        if file.content_type and not file.content_type.startswith('application/pdf'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Content type must be application/pdf"
            )
        
        # Note: File size will be checked during processing to avoid loading entire file into memory
        logger.info(f"File upload validation passed: {file.filename}")
        return file
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="File validation failed"
        )


async def save_uploaded_file(
    file: Annotated[UploadFile, Depends(validate_file_upload)],
    app_settings: Annotated[Settings, Depends(get_settings)]
) -> Path:
    """
    Dependency to save uploaded file to temporary location.
    Returns path to the saved file.
    """
    try:
        # Ensure upload directory exists
        upload_dir = Path(app_settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=f"_{file.filename}",
            dir=upload_dir
        )
        temp_path = Path(temp_file.name)
        
        # Save uploaded file
        async with aiofiles.open(temp_path, 'wb') as f:
            content = await file.read()
            
            # Check file size
            if len(content) > app_settings.max_file_size:
                temp_path.unlink(missing_ok=True)  # Cleanup
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File too large: {len(content)} bytes (max: {app_settings.max_file_size})"
                )
            
            await f.write(content)
        
        logger.info(f"File saved to: {temp_path}")
        return temp_path
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File save error: {e}")
        # Cleanup on error
        if 'temp_path' in locals():
            temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded file"
        )


class FileCleanup:
    """Context manager for automatic file cleanup."""
    
    def __init__(self, file_path: Path):
        self.file_path = file_path
    
    def __enter__(self):
        return self.file_path
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.file_path.exists():
                self.file_path.unlink()
                logger.debug(f"Cleaned up temporary file: {self.file_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup file {self.file_path}: {e}")


async def cleanup_service_resources():
    """
    Cleanup function to be called on application shutdown.
    Cleans up all service resources.
    """
    global _rag_service
    
    try:
        if _rag_service:
            await _rag_service.cleanup()
            _rag_service = None
            logger.info("Service resources cleaned up")
    except Exception as e:
        logger.error(f"Error during service cleanup: {e}")


# Type aliases for dependency injection
SettingsDep = Annotated[Settings, Depends(get_settings)]
RAGServiceDep = Annotated[RAGService, Depends(get_rag_service)]
ValidatedFileDep = Annotated[UploadFile, Depends(validate_file_upload)]
SavedFileDep = Annotated[Path, Depends(save_uploaded_file)]