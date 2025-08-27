"""
PDF processing service using PyMuPDF for document ingestion.
Handles PDF parsing, metadata extraction, and semantic chunking.
"""

import os
import logging
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

import fitz  # PyMuPDF
from llama_index.core.schema import Document, TextNode
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.embeddings import BaseEmbedding

from app.config import Settings

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Custom exception for PDF processing operations."""
    pass


def clean_metadata_for_pinecone(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean metadata dictionary to ensure compatibility with Pinecone.
    Removes None values and ensures all values are strings, numbers, booleans, or lists of strings.
    """
    cleaned = {}
    for key, value in metadata.items():
        if value is not None:
            # Convert values to Pinecone-compatible types
            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            elif isinstance(value, list) and all(isinstance(item, str) for item in value):
                cleaned[key] = value
            elif isinstance(value, dict):
                # Convert dict to string representation
                cleaned[key] = str(value)
            else:
                # Convert other types to string
                cleaned[key] = str(value)
    return cleaned


class PDFMetadata:
    """Container for PDF metadata."""
    
    def __init__(
        self,
        filename: str,
        file_hash: str,
        total_pages: int,
        title: Optional[str] = None,
        author: Optional[str] = None,
        subject: Optional[str] = None,
        creator: Optional[str] = None,
        producer: Optional[str] = None,
        creation_date: Optional[datetime] = None,
        modification_date: Optional[datetime] = None,
        file_size: Optional[int] = None
    ):
        self.filename = filename
        self.file_hash = file_hash
        self.total_pages = total_pages
        self.title = title
        self.author = author
        self.subject = subject
        self.creator = creator
        self.producer = producer
        self.creation_date = creation_date
        self.modification_date = modification_date
        self.file_size = file_size
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary, filtering out None values for Pinecone compatibility."""
        metadata = {
            "filename": self.filename,
            "file_hash": self.file_hash,
            "total_pages": self.total_pages,
        }
        
        # Only add non-None values to avoid Pinecone rejection
        if self.title:
            metadata["title"] = self.title
        if self.author:
            metadata["author"] = self.author
        if self.subject:
            metadata["subject"] = self.subject
        if self.creator:
            metadata["creator"] = self.creator
        if self.producer:
            metadata["producer"] = self.producer
        if self.creation_date:
            metadata["creation_date"] = self.creation_date.isoformat()
        if self.modification_date:
            metadata["modification_date"] = self.modification_date.isoformat()
        if self.file_size:
            metadata["file_size"] = self.file_size
            
        return metadata


class PDFProcessor:
    """
    PDF processing service using PyMuPDF.
    Handles PDF parsing, text extraction, and semantic chunking.
    """
    
    def __init__(self, settings: Settings, embedding_model: BaseEmbedding):
        self.settings = settings
        self.embedding_model = embedding_model
        self.rag_config = settings.rag_config
        
        # Initialize semantic splitter
        self.semantic_splitter = SemanticSplitterNodeParser(
            embed_model=embedding_model,
            buffer_size=1,  # Number of sentences to look ahead/behind
            breakpoint_percentile_threshold=95,  # Threshold for semantic breaks
            include_metadata=True,
            include_prev_next_rel=True
        )
        
        logger.info("PDF processor initialized with semantic chunking")
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA-256 hash of the file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def _extract_pdf_metadata(self, pdf_doc: fitz.Document, file_path: Path) -> PDFMetadata:
        """Extract metadata from PDF document."""
        try:
            # Get file stats
            stat = file_path.stat()
            
            # Get PDF metadata
            metadata = pdf_doc.metadata
            
            # Parse dates
            creation_date = None
            modification_date = None
            
            if metadata.get("creationDate"):
                try:
                    # PyMuPDF date format: D:YYYYMMDDHHmmSSOHH'mm'
                    date_str = metadata["creationDate"]
                    if date_str.startswith("D:"):
                        date_str = date_str[2:]
                    # Simple parsing for basic format
                    if len(date_str) >= 14:
                        year = int(date_str[0:4])
                        month = int(date_str[4:6])
                        day = int(date_str[6:8])
                        hour = int(date_str[8:10])
                        minute = int(date_str[10:12])
                        second = int(date_str[12:14])
                        creation_date = datetime(year, month, day, hour, minute, second)
                except Exception as e:
                    logger.warning(f"Failed to parse creation date: {e}")
            
            if metadata.get("modDate"):
                try:
                    date_str = metadata["modDate"]
                    if date_str.startswith("D:"):
                        date_str = date_str[2:]
                    if len(date_str) >= 14:
                        year = int(date_str[0:4])
                        month = int(date_str[4:6])
                        day = int(date_str[6:8])
                        hour = int(date_str[8:10])
                        minute = int(date_str[10:12])
                        second = int(date_str[12:14])
                        modification_date = datetime(year, month, day, hour, minute, second)
                except Exception as e:
                    logger.warning(f"Failed to parse modification date: {e}")
            
            return PDFMetadata(
                filename=file_path.name,
                file_hash=self._calculate_file_hash(file_path),
                total_pages=pdf_doc.page_count,
                title=metadata.get("title", "").strip() or None,
                author=metadata.get("author", "").strip() or None,
                subject=metadata.get("subject", "").strip() or None,
                creator=metadata.get("creator", "").strip() or None,
                producer=metadata.get("producer", "").strip() or None,
                creation_date=creation_date,
                modification_date=modification_date,
                file_size=stat.st_size
            )
            
        except Exception as e:
            logger.error(f"Failed to extract PDF metadata: {e}")
            return PDFMetadata(
                filename=file_path.name,
                file_hash=self._calculate_file_hash(file_path),
                total_pages=pdf_doc.page_count
            )
    
    def _extract_text_from_pdf(self, pdf_doc: fitz.Document, metadata: PDFMetadata) -> List[Document]:
        """Extract text from PDF pages and create LlamaIndex documents."""
        documents = []
        
        for page_num in range(pdf_doc.page_count):
            try:
                page = pdf_doc[page_num]
                text = page.get_text()
                
                # Skip empty pages
                if not text.strip():
                    logger.debug(f"Skipping empty page {page_num + 1}")
                    continue
                
                # Create document metadata
                doc_metadata = clean_metadata_for_pinecone({
                    **metadata.to_dict(),
                    "page_number": page_num + 1,
                    "page_label": f"Page {page_num + 1}",
                    "source": "pdf_upload",
                    "processing_timestamp": datetime.utcnow().isoformat()
                })
                
                # Create LlamaIndex document
                document = Document(
                    text=text,
                    metadata=doc_metadata,
                    id_=f"{metadata.file_hash}_page_{page_num + 1}"
                )
                
                documents.append(document)
                
            except Exception as e:
                logger.error(f"Failed to extract text from page {page_num + 1}: {e}")
                continue
        
        logger.info(f"Extracted text from {len(documents)} pages")
        return documents
    
    def _create_semantic_chunks(self, documents: List[Document]) -> List[TextNode]:
        """Create semantic chunks from documents using LlamaIndex semantic splitter."""
        try:
            # Use semantic splitter to create nodes
            nodes = self.semantic_splitter.get_nodes_from_documents(documents)
            
            # Enhance node metadata for better citations
            enhanced_nodes = []
            for i, node in enumerate(nodes):
                # Add chunk-specific metadata
                additional_metadata = {
                    "chunk_id": f"chunk_{i}",
                    "chunk_index": i,
                    "total_chunks": len(nodes),
                    "chunk_size": len(node.text),
                    "chunking_method": "semantic"
                }
                
                # Clean existing metadata and merge with new metadata
                cleaned_metadata = clean_metadata_for_pinecone({
                    **node.metadata,
                    **additional_metadata
                })
                
                # Replace node metadata with cleaned version
                node.metadata = cleaned_metadata
                
                # Ensure node has a unique ID
                if not node.node_id:
                    base_id = node.metadata.get("file_hash", "unknown")
                    page_num = node.metadata.get("page_number", "unknown")
                    node.node_id = f"{base_id}_page_{page_num}_chunk_{i}"
                
                enhanced_nodes.append(node)
            
            logger.info(f"Created {len(enhanced_nodes)} semantic chunks")
            return enhanced_nodes
            
        except Exception as e:
            logger.error(f"Failed to create semantic chunks: {e}")
            raise PDFProcessingError(f"Semantic chunking failed: {e}")
    
    async def process_pdf(self, file_path: Path) -> List[TextNode]:
        """
        Process a PDF file and return semantic chunks as TextNodes.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of TextNode objects with semantic chunks
            
        Raises:
            PDFProcessingError: If processing fails
        """
        try:
            logger.info(f"Processing PDF: {file_path}")
            
            # Validate file exists
            if not file_path.exists():
                raise PDFProcessingError(f"File not found: {file_path}")
            
            # Validate file size
            file_size = file_path.stat().st_size
            if file_size > self.settings.max_file_size:
                raise PDFProcessingError(
                    f"File too large: {file_size} bytes (max: {self.settings.max_file_size})"
                )
            
            # Open PDF document
            pdf_doc = fitz.open(file_path)
            
            try:
                # Extract metadata
                metadata = self._extract_pdf_metadata(pdf_doc, file_path)
                logger.info(f"Extracted metadata: {metadata.total_pages} pages")
                
                # Extract text from pages
                documents = self._extract_text_from_pdf(pdf_doc, metadata)
                
                if not documents:
                    raise PDFProcessingError("No text content found in PDF")
                
                # Create semantic chunks
                nodes = self._create_semantic_chunks(documents)
                
                logger.info(f"Successfully processed PDF: {len(nodes)} chunks created")
                return nodes
                
            finally:
                pdf_doc.close()
                
        except PDFProcessingError:
            raise
        except Exception as e:
            logger.error(f"Unexpected error processing PDF: {e}")
            raise PDFProcessingError(f"PDF processing failed: {e}")
    
    async def validate_pdf(self, file_path: Path) -> Dict[str, Any]:
        """
        Validate a PDF file without processing it.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary with validation results
        """
        try:
            # Check file existence
            if not file_path.exists():
                return {
                    "valid": False,
                    "error": "File not found"
                }
            
            # Check file size
            file_size = file_path.stat().st_size
            if file_size > self.settings.max_file_size:
                return {
                    "valid": False,
                    "error": f"File too large: {file_size} bytes (max: {self.settings.max_file_size})"
                }
            
            # Try to open PDF
            try:
                pdf_doc = fitz.open(file_path)
                page_count = pdf_doc.page_count
                pdf_doc.close()
                
                return {
                    "valid": True,
                    "page_count": page_count,
                    "file_size": file_size
                }
                
            except Exception as e:
                return {
                    "valid": False,
                    "error": f"Invalid PDF file: {e}"
                }
                
        except Exception as e:
            return {
                "valid": False,
                "error": f"Validation failed: {e}"
            }