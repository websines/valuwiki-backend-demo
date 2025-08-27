"""
Modern document processing using unstructured-io for better structure understanding.
Handles PDFs, Word docs, and other formats with proper document structure parsing.
"""

import logging
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from llama_index.core.schema import Document, TextNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import UnstructuredReader
from unstructured.documents.elements import Element

from app.config import Settings

logger = logging.getLogger(__name__)


class UnstructuredDocumentProcessor:
    """
    Modern document processor using unstructured-io.
    Provides better document structure understanding and cleaner text extraction.
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.rag_config = settings.rag_config
        
        # Initialize unstructured reader
        self.reader = UnstructuredReader()
        
        # Initialize text splitter for final chunking
        self.text_splitter = SentenceSplitter(
            chunk_size=self.rag_config.chunk_size,
            chunk_overlap=self.rag_config.chunk_overlap,
            include_metadata=True,
            include_prev_next_rel=True
        )
        
        logger.info("Unstructured document processor initialized")
    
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
            
            # Check file extension
            supported_extensions = {'.pdf', '.docx', '.doc', '.txt', '.md', '.html', '.htm'}
            if file_path.suffix.lower() not in supported_extensions:
                return {
                    "valid": False,
                    "error": f"Unsupported file type: {file_path.suffix}"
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
    
    def _extract_clean_metadata(self, elements: List[Element], file_path: Path) -> Dict[str, Any]:
        """
        Extract clean metadata from unstructured elements.
        
        Args:
            elements: Parsed document elements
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
            "processor_version": "unstructured-0.15.13",
            "total_elements": len(elements)
        }
        
        # Extract document-level metadata from elements if available
        title_elements = [e for e in elements if hasattr(e, 'category') and e.category == 'Title']
        if title_elements:
            # Use the first title as document title
            metadata["title"] = str(title_elements[0]).strip()
        
        # Count different element types
        element_counts = {}
        for element in elements:
            if hasattr(element, 'category'):
                category = element.category
                element_counts[category] = element_counts.get(category, 0) + 1
        
        metadata["element_types"] = element_counts
        
        return metadata
    
    def _elements_to_structured_chunks(self, elements: List[Element], base_metadata: Dict[str, Any]) -> List[Document]:
        """
        Convert unstructured elements to structured document chunks.
        
        Args:
            elements: Parsed document elements
            base_metadata: Base metadata for all chunks
            
        Returns:
            List of Document objects with clean structure
        """
        documents = []
        current_section = None
        section_content = []
        
        for i, element in enumerate(elements):
            element_text = str(element).strip()
            if not element_text:
                continue
                
            # Create element-specific metadata
            element_metadata = base_metadata.copy()
            element_metadata.update({
                "element_index": i,
                "element_type": getattr(element, 'category', 'Unknown'),
            })
            
            # Add page information if available
            if hasattr(element, 'metadata') and element.metadata:
                if hasattr(element.metadata, 'page_number'):
                    element_metadata["page_number"] = element.metadata.page_number
                if hasattr(element.metadata, 'coordinates'):
                    # Store coordinates for future reference but don't include in LLM context
                    element_metadata["has_coordinates"] = True
            
            # Handle different element types
            element_category = getattr(element, 'category', 'Unknown')
            
            if element_category in ['Title', 'Header']:
                # Finalize previous section if exists
                if section_content:
                    section_text = '\n\n'.join(section_content)
                    if section_text.strip():
                        section_doc = Document(
                            text=section_text,
                            metadata={**base_metadata, "section": current_section or "Introduction", "content_type": "section"}
                        )
                        documents.append(section_doc)
                
                # Start new section
                current_section = element_text
                section_content = [element_text]
                
            elif element_category in ['NarrativeText', 'Text', 'ListItem', 'FigureCaption']:
                # Add to current section
                section_content.append(element_text)
                
            elif element_category == 'Table':
                # Handle tables separately to preserve structure
                table_doc = Document(
                    text=f"Table:\n{element_text}",
                    metadata={**element_metadata, "content_type": "table", "section": current_section or "Data"}
                )
                documents.append(table_doc)
                
            else:
                # Handle other element types
                other_doc = Document(
                    text=element_text,
                    metadata={**element_metadata, "content_type": element_category.lower(), "section": current_section or "Content"}
                )
                documents.append(other_doc)
        
        # Finalize last section
        if section_content:
            section_text = '\n\n'.join(section_content)
            if section_text.strip():
                section_doc = Document(
                    text=section_text,
                    metadata={**base_metadata, "section": current_section or "Conclusion", "content_type": "section"}
                )
                documents.append(section_doc)
        
        return documents
    
    async def process_document(self, file_path: Path) -> List[TextNode]:
        """
        Process document using unstructured-io for better structure understanding.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of TextNode objects ready for indexing
        """
        try:
            logger.info(f"Processing document with unstructured-io: {file_path}")
            
            # Parse document with unstructured
            documents = self.reader.load_data(file=str(file_path))
            
            if not documents:
                raise ValueError("No content extracted from document")
            
            # The UnstructuredReader returns Document objects, but we need the raw elements
            # for better processing. Let's use unstructured directly for more control.
            from unstructured.partition.auto import partition
            
            # Parse document elements directly
            elements = partition(filename=str(file_path))
            
            if not elements:
                raise ValueError("No elements extracted from document")
            
            logger.info(f"Extracted {len(elements)} elements from document")
            
            # Extract clean metadata
            base_metadata = self._extract_clean_metadata(elements, file_path)
            
            # Convert to structured documents
            structured_docs = self._elements_to_structured_chunks(elements, base_metadata)
            
            if not structured_docs:
                raise ValueError("No structured content created from document")
            
            # Final chunking with text splitter
            all_nodes = []
            for doc in structured_docs:
                # Split into final chunks
                nodes = self.text_splitter.get_nodes_from_documents([doc])
                
                # Clean up node metadata - ensure only clean, relevant metadata
                for node in nodes:
                    # Remove any technical unstructured metadata that shouldn't reach the LLM
                    clean_metadata = {
                        k: v for k, v in node.metadata.items() 
                        if k not in ['element_index', 'has_coordinates', 'processor_version']
                    }
                    node.metadata = clean_metadata
                    
                    # Ensure chunk_id for tracking
                    node.metadata["chunk_id"] = node.node_id
                
                all_nodes.extend(nodes)
            
            logger.info(f"Created {len(all_nodes)} text nodes for indexing")
            return all_nodes
            
        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            raise e