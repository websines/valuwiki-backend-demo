"""
Modern document processing using IBM Docling for superior PDF structure understanding.
Converts PDFs to structured formats with proper layout and table recognition.
"""

import logging
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from llama_index.core.schema import Document, TextNode
from llama_index.core.node_parser import SentenceSplitter
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import ConversionStatus

from app.config import Settings

logger = logging.getLogger(__name__)


class DoclingDocumentProcessor:
    """
    Modern document processor using IBM Docling.
    Provides superior PDF structure understanding with layout and table recognition.
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.rag_config = settings.rag_config
        
        # Initialize Docling converter
        self.converter = DocumentConverter()
        
        # Initialize text splitter for final chunking
        self.text_splitter = SentenceSplitter(
            chunk_size=self.rag_config.citation_chunk_size,
            chunk_overlap=self.rag_config.citation_chunk_overlap,
            include_metadata=True,
            include_prev_next_rel=True
        )
        
        logger.info("Docling document processor initialized")
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA-256 hash of the file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    async def validate_document(self, file_path: Path) -> Dict[str, Any]:
        """
        Validate document and extract basic metadata.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary with validation results
        """
        try:
            if not file_path.exists():
                return {"valid": False, "error": "File not found"}
            
            # Check file size
            file_size = file_path.stat().st_size
            max_size = self.settings.max_file_size
            
            if file_size > max_size:
                return {
                    "valid": False, 
                    "error": f"File too large: {file_size / (1024*1024):.1f}MB > {max_size / (1024*1024):.1f}MB"
                }
            
            # Check file extension - Docling supports many formats
            supported_extensions = {
                '.pdf', '.docx', '.doc', '.pptx', '.ppt', 
                '.xlsx', '.xls', '.html', '.htm', '.txt', '.md'
            }
            if file_path.suffix.lower() not in supported_extensions:
                return {
                    "valid": False,
                    "error": f"Unsupported file type: {file_path.suffix}. Supported: {', '.join(supported_extensions)}"
                }
            
            return {
                "valid": True,
                "file_size": file_size,
                "extension": file_path.suffix.lower(),
                "name": file_path.name
            }
            
        except Exception as e:
            logger.error(f"Document validation failed: {e}")
            return {"valid": False, "error": str(e)}
    
    def _extract_clean_metadata(self, docling_doc, file_path: Path) -> Dict[str, Any]:
        """
        Extract clean metadata from Docling document.
        
        Args:
            docling_doc: Parsed Docling document
            file_path: Path to the document
            
        Returns:
            Clean metadata dictionary
        """
        # Calculate file hash
        file_hash = self._calculate_file_hash(file_path)
        
        # Extract basic file info
        stat = file_path.stat()
        
        # Build clean metadata
        metadata = {
            "filename": file_path.name,
            "file_hash": file_hash,
            "file_size": stat.st_size,
            "file_extension": file_path.suffix.lower(),
            "processing_timestamp": datetime.utcnow().isoformat(),
            "processor": "docling-2.12.1"
        }
        
        # Extract document-level metadata from Docling if available
        if hasattr(docling_doc, 'title') and docling_doc.title:
            metadata["title"] = docling_doc.title
        
        if hasattr(docling_doc, 'description') and docling_doc.description:
            metadata["description"] = docling_doc.description
            
        # Extract page count if available
        if hasattr(docling_doc, 'pages'):
            metadata["page_count"] = len(docling_doc.pages)
        
        return metadata
    
    def _docling_to_structured_chunks(self, docling_doc, base_metadata: Dict[str, Any]) -> List[Document]:
        """
        Convert Docling document to structured chunks.
        
        Args:
            docling_doc: Parsed Docling document
            base_metadata: Base metadata for all chunks
            
        Returns:
            List of Document objects with clean structure
        """
        documents = []
        
        # Export to markdown for better structure preservation
        try:
            markdown_content = docling_doc.export_to_markdown()
            
            if not markdown_content or not markdown_content.strip():
                logger.warning("No markdown content extracted from document")
                return documents
            
            # Split markdown by sections (headers)
            sections = self._split_markdown_by_sections(markdown_content)
            
            for i, (section_title, section_content) in enumerate(sections):
                if not section_content.strip():
                    continue
                
                # Create section metadata
                section_metadata = base_metadata.copy()
                section_metadata.update({
                    "section_index": i,
                    "section_title": section_title or f"Section {i+1}",
                    "content_type": "section"
                })
                
                # Create document for this section
                doc = Document(
                    text=section_content.strip(),
                    metadata=section_metadata
                )
                documents.append(doc)
                
        except Exception as e:
            logger.error(f"Error processing Docling document to markdown: {e}")
            # Fallback to plain text if markdown export fails
            try:
                text_content = docling_doc.export_to_text()
                if text_content and text_content.strip():
                    doc = Document(
                        text=text_content.strip(),
                        metadata={**base_metadata, "content_type": "full_document"}
                    )
                    documents.append(doc)
            except Exception as fallback_error:
                logger.error(f"Fallback text export also failed: {fallback_error}")
        
        return documents
    
    def _split_markdown_by_sections(self, markdown_content: str) -> List[tuple[str, str]]:
        """
        Split markdown content by headers to create logical sections.
        
        Args:
            markdown_content: Markdown text content
            
        Returns:
            List of (section_title, section_content) tuples
        """
        lines = markdown_content.split('\n')
        sections = []
        current_section_title = None
        current_section_content = []
        
        for line in lines:
            # Check if line is a header (starts with #)
            if line.strip().startswith('#'):
                # Save previous section if exists
                if current_section_content:
                    content = '\n'.join(current_section_content).strip()
                    if content:
                        sections.append((current_section_title, content))
                
                # Start new section
                current_section_title = line.strip().lstrip('#').strip()
                current_section_content = [line]  # Include header in content
            else:
                current_section_content.append(line)
        
        # Add last section
        if current_section_content:
            content = '\n'.join(current_section_content).strip()
            if content:
                sections.append((current_section_title, content))
        
        # If no sections were found, treat entire content as one section
        if not sections and markdown_content.strip():
            sections.append(("Document Content", markdown_content.strip()))
        
        return sections
    
    async def process_document(self, file_path: Path) -> List[TextNode]:
        """
        Process document using IBM Docling for superior structure understanding.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of TextNode objects ready for indexing
        """
        try:
            logger.info(f"Processing document with Docling: {file_path}")
            
            # Convert document with Docling
            result = self.converter.convert(str(file_path))
            
            # Check conversion status
            if result.status != ConversionStatus.SUCCESS:
                raise ValueError(f"Docling conversion failed with status: {result.status}")
            
            docling_doc = result.document
            
            if not docling_doc:
                raise ValueError("No document content extracted by Docling")
            
            logger.info(f"Docling successfully processed document")
            
            # Extract clean metadata
            base_metadata = self._extract_clean_metadata(docling_doc, file_path)
            
            # Convert to structured documents
            structured_docs = self._docling_to_structured_chunks(docling_doc, base_metadata)
            
            if not structured_docs:
                raise ValueError("No structured content created from document")
            
            # Final chunking with text splitter
            all_nodes = []
            for doc in structured_docs:
                # Split into final chunks
                nodes = self.text_splitter.get_nodes_from_documents([doc])
                
                # Clean up node metadata - only relevant metadata for RAG
                for node in nodes:
                    # Keep only clean, relevant metadata
                    clean_metadata = {
                        k: v for k, v in node.metadata.items() 
                        if k not in ['processing_timestamp', 'processor']  # Remove technical metadata
                    }
                    node.metadata = clean_metadata
                    
                    # Ensure chunk_id for tracking
                    node.metadata["chunk_id"] = node.node_id
                
                all_nodes.extend(nodes)
            
            logger.info(f"Created {len(all_nodes)} clean text nodes for indexing")
            return all_nodes
            
        except Exception as e:
            logger.error(f"Docling document processing failed: {e}")
            raise e