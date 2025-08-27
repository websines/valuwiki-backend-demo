"""
Core RAG service with LlamaIndex RetrieverQueryEngine and Docling document processing.
Handles document ingestion, indexing, and clean citation-aware querying.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer, ResponseMode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode
from app.services.custom_embeddings import CustomOpenAIEmbedding, CustomOpenAILLM
# Response type will be handled generically
from llama_index.core.postprocessor import SentenceTransformerRerank

from app.config import Settings as AppSettings
from app.services.vector_store import VectorStoreManager
from app.services.pdf_processor import PDFProcessor
from app.services.docling_processor import DoclingDocumentProcessor

logger = logging.getLogger(__name__)


def clean_llm_response(response_text: str) -> str:
    """
    Clean LLM response by removing thinking tags and other unwanted content.
    
    Args:
        response_text: Raw response from LLM
        
    Returns:
        Cleaned response text
    """
    if not response_text:
        return response_text
    
    # More aggressive removal of <think> tags and their content (any variant)
    cleaned = re.sub(r'<think[^>]*>.*?</think[^>]*>', '', response_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<thinking[^>]*>.*?</thinking[^>]*>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove all XML-like tags that thinking models commonly use
    cleaned = re.sub(r'</?(?:think|thinking|thought|reason|reasoning|analysis|draft|source|meta|context|internal|scratch|note)(?:[^>]*)>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove source tags and meta content from thinking models (with content)
    cleaned = re.sub(r'<source_[^>]*>.*?</source_[^>]*>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<draft_[^>]*>.*?</draft_[^>]*>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove common thinking model structured outputs (more aggressive)
    cleaned = re.sub(r'Answerable\s*[<:]?.*?[>:]?', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r'Answer\s*report\s*[<:]?.*?[>:]?', '', cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r'Answer\s*:', '', cleaned, flags=re.IGNORECASE)
    
    # Remove markdown-style thinking patterns
    cleaned = re.sub(r'\*\*Thinking:\*\*.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'\*Thinking:\*.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'## Thinking.*?(?=\n##|\n\n|$)', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'# Thinking.*?(?=\n#|\n\n|$)', '', cleaned, flags=re.DOTALL)
    
    # Remove bracketed thinking sections
    cleaned = re.sub(r'\[Thinking:.*?\]', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'\[Think:.*?\]', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove parenthetical thinking
    cleaned = re.sub(r'\(thinking:.*?\)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Clean up structured thinking artifacts like repeated patterns
    cleaned = re.sub(r'(The user\'s argument against the \w+ cause theory\n?)+', '', cleaned, flags=re.IGNORECASE)
    
    # Remove thinking model meta-commentary patterns
    cleaned = re.sub(r'From the context[,.]? it appears that[^.]*\.', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Looking at the context[,.]?[^.]*\.', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Based on the provided sources[,.]?[^.]*\.', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Let me (?:think|analyze|consider)[^.]*\.', '', cleaned, flags=re.IGNORECASE)
    
    # Remove system/meta instructions that leak through
    cleaned = re.sub(r'(?:I need to|I should|I must|I will) (?:think|analyze|consider|examine)[^.]*\.', '', cleaned, flags=re.IGNORECASE)
    
    # Remove exposed thinking process patterns
    cleaned = re.sub(r'The context shows.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'Looking at the content.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'Based on the context.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'The query asks.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'This seems to be asking.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'I can determine that.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'I need to craft.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'Let me (?:formulate|craft|try).*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'Actually,.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'But I need to be careful.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'The instruction says.*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove step-by-step reasoning that leaked through
    cleaned = re.sub(r'(?:Looking at|Based on|Given|Considering) (?:the )?(?:context|content|information|data).*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove meta-analysis about the query itself
    cleaned = re.sub(r'The query (?:is|seems|appears).*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'This (?:query|question|request) (?:is|seems|appears).*?(?=\n\n|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove entire exposed reasoning chains that start with specific patterns
    cleaned = re.sub(r'The context shows multiple.*?(?=This paper is|The paper is|\Z)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'Looking at the content snippets:.*?(?=This paper is|The paper is|\Z)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove exposed step-by-step analysis
    cleaned = re.sub(r'\d+\.\s+There\'s (?:information|content|a section).*?(?=This paper is|The paper is|\Z)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove reasoning about answer formulation  
    cleaned = re.sub(r'I think (?:the most appropriate|my) answer.*?(?=This paper is|The paper is|\Z)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'Let me craft a response.*?(?=This paper is|The paper is|\Z)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove any remaining exposed internal monologue
    cleaned = re.sub(r'(?:Never directly reference|I could make it|This is a bit vague).*?(?=This paper is|The paper is|\Z)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove repetitive numbered points that don't make sense in final response
    cleaned = re.sub(r'^\d+\.\s*$', '', cleaned, flags=re.MULTILINE)
    
    # Remove overly long URLs that might break layout
    cleaned = re.sub(r'https?://[^\s]{100,}', '[URL]', cleaned)
    
    # Clean up excessive whitespace and empty lines
    cleaned = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned)  # Multiple newlines to double
    cleaned = re.sub(r'^\s+|\s+$', '', cleaned, flags=re.MULTILINE)  # Trim lines
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)  # No more than double newlines
    cleaned = cleaned.strip()
    
    # Ensure we don't have completely empty responses
    if not cleaned or cleaned.isspace():
        return "I apologize, but I wasn't able to generate a proper response. Please try rephrasing your question."
    
    return cleaned


class RAGServiceError(Exception):
    """Custom exception for RAG service operations."""
    pass


class CitationResult:
    """Container for citation query results."""
    
    def __init__(
        self,
        answer: str,
        citations: List[Dict[str, Any]],
        source_nodes: List[NodeWithScore],
        query: str,
        processing_time: float
    ):
        self.answer = answer
        self.citations = citations
        self.source_nodes = source_nodes
        self.query = query
        self.processing_time = processing_time
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary format."""
        return {
            "answer": self.answer,
            "citations": self.citations,
            "query": self.query,
            "processing_time": self.processing_time,
            "source_count": len(self.source_nodes),
            "timestamp": datetime.utcnow().isoformat()
        }


class RAGService:
    """
    Core RAG service with citation support.
    Manages document ingestion, indexing, and citation-aware querying.
    """
    
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.rag_config = settings.rag_config
        self.openai_config = settings.openai_config
        
        # Initialize LLM with custom class to support any model name
        self.llm = CustomOpenAILLM(
            api_base=self.openai_config.api_base,
            api_key=self.openai_config.api_key,
            model_name=self.openai_config.llm_model_name,
            temperature=0.1  # Low temperature for consistent responses
        )
        
        # Initialize embedding model with custom class to support any model name
        self.embedding_model = CustomOpenAIEmbedding(
            api_base=self.openai_config.api_base,
            api_key=self.openai_config.api_key,
            model_name=self.openai_config.embedding_model_name
        )
        
        # Configure global LlamaIndex Settings to use our custom models
        Settings.llm = self.llm
        Settings.embed_model = self.embedding_model
        
        # Initialize vector store manager
        self.vector_store_manager = VectorStoreManager(settings)
        
        # Initialize processors
        self.pdf_processor = PDFProcessor(settings, self.embedding_model)  # Keep as fallback
        self.docling_processor = DoclingDocumentProcessor(settings)  # Primary processor
        
        # Initialize components
        self._index: Optional[VectorStoreIndex] = None
        self._query_engine: Optional[RetrieverQueryEngine] = None
        self._reranker: Optional[SentenceTransformerRerank] = None
        
        # Citation-specific text splitter for granular citations
        self._citation_splitter = SentenceSplitter(
            chunk_size=self.rag_config.citation_chunk_size,
            chunk_overlap=self.rag_config.citation_chunk_overlap
        )
        
        # Initialize re-ranker if enabled
        if self.rag_config.enable_reranking:
            try:
                self._reranker = SentenceTransformerRerank(
                    model=self.rag_config.rerank_model,
                    top_n=self.rag_config.rerank_top_k
                )
                logger.info(f"Re-ranker initialized with model: {self.rag_config.rerank_model}")
            except Exception as e:
                logger.warning(f"Failed to initialize re-ranker: {e}. Continuing without re-ranking.")
                self._reranker = None
        
        logger.info("RAG service initialized")
    
    async def initialize(self) -> None:
        """Initialize the RAG service components."""
        try:
            # Get or create vector store index
            vector_store = await self.vector_store_manager.get_store()
            self._index = await vector_store.get_or_create_index(embed_model=self.embedding_model)
            
            # Initialize query engine
            await self._setup_query_engine()
            
            logger.info("RAG service initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {e}")
            raise RAGServiceError(f"Initialization failed: {e}")
    
    async def _setup_query_engine(self) -> None:
        """Setup the query engine with clean response handling."""
        try:
            if self._index is None:
                raise RAGServiceError("Index not initialized")
            
            # Get retriever from index
            retriever = self._index.as_retriever(
                similarity_top_k=self.rag_config.similarity_top_k
            )
            
            # Configure response synthesizer for clean responses
            response_synthesizer = get_response_synthesizer(
                llm=self.llm,
                response_mode=ResponseMode.COMPACT,
                use_async=True
            )
            
            # Prepare node postprocessors (optional re-ranker)
            node_postprocessors = []
            if self._reranker is not None:
                node_postprocessors.append(self._reranker)
                logger.info(f"Re-ranker added to query engine pipeline")
            
            # Create retriever query engine with clean context
            self._query_engine = RetrieverQueryEngine.from_args(
                retriever=retriever,
                response_synthesizer=response_synthesizer,
                node_postprocessors=node_postprocessors,
                use_async=True
            )
            
            rerank_status = "enabled" if self._reranker else "disabled"
            logger.info(f"Query engine configured (re-ranking: {rerank_status})")
            
        except Exception as e:
            logger.error(f"Failed to setup query engine: {e}")
            raise RAGServiceError(f"Query engine setup failed: {e}")
    
    def _create_citation_nodes(self, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """
        Create granular citation nodes from retrieved nodes.
        This splits larger chunks into smaller, more precise citation sources.
        """
        citation_nodes: List[NodeWithScore] = []
        
        for node_with_score in nodes:
            original_node = node_with_score.node
            
            # Split the node content into smaller chunks for citations
            text_chunks = self._citation_splitter.split_text(
                original_node.get_content(metadata_mode=MetadataMode.NONE)
            )
            
            for i, text_chunk in enumerate(text_chunks):
                # Create citation text with source number
                citation_text = f"Source {len(citation_nodes) + 1}:\n{text_chunk}\n"
                
                # Create new citation node
                citation_node = TextNode(
                    text=citation_text,
                    metadata=original_node.metadata.copy(),
                    id_=f"{original_node.node_id}_citation_{i}"
                )
                
                # Add citation-specific metadata
                citation_node.metadata.update({
                    "citation_index": len(citation_nodes) + 1,
                    "source_node_id": original_node.node_id,
                    "citation_chunk_index": i,
                    "is_citation_node": True
                })
                
                citation_nodes.append(
                    NodeWithScore(node=citation_node, score=node_with_score.score)
                )
        
        return citation_nodes
    
    def _extract_citations(self, response) -> List[Dict[str, Any]]:
        """Extract citation information from query response."""
        citations = []
        
        for i, source_node in enumerate(response.source_nodes):
            node = source_node.node
            metadata = node.metadata
            
            citation = {
                "citation_number": i + 1,
                "text_snippet": node.get_content()[:200] + "..." if len(node.get_content()) > 200 else node.get_content(),
                "score": source_node.score if hasattr(source_node, 'score') else None,
                "source_metadata": {
                    "filename": metadata.get("filename"),
                    "page_number": metadata.get("page_number"),
                    "page_label": metadata.get("page_label"),
                    "chunk_id": metadata.get("chunk_id"),
                    "file_hash": metadata.get("file_hash"),
                    "title": metadata.get("title"),
                    "author": metadata.get("author")
                }
            }
            
            # Remove None values
            citation["source_metadata"] = {
                k: v for k, v in citation["source_metadata"].items() if v is not None
            }
            
            citations.append(citation)
        
        return citations
    
    async def ingest_document(self, file_path: Path) -> Dict[str, Any]:
        """
        Ingest a document into the RAG system using Docling for better structure understanding.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary with ingestion results
        """
        try:
            start_time = datetime.utcnow()
            
            # Validate document with Docling processor
            validation_result = await self.docling_processor.validate_document(file_path)
            if not validation_result["valid"]:
                raise RAGServiceError(f"Invalid document: {validation_result['error']}")
            
            # Process document into structured chunks with Docling
            nodes = await self.docling_processor.process_document(file_path)
            
            # Ensure RAG service is initialized
            if self._index is None:
                await self.initialize()
            
            # Add nodes to the vector store
            self._index.insert_nodes(nodes)
            
            # Reconfigure query engine with updated index
            await self._setup_query_engine()
            
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            
            result = {
                "success": True,
                "filename": file_path.name,
                "chunks_created": len(nodes),
                "file_extension": file_path.suffix.lower(),
                "processing_time": processing_time,
                "file_hash": nodes[0].metadata.get("file_hash") if nodes else None,
                "processor": "docling"
            }
            
            logger.info(f"Successfully ingested document: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Document ingestion failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "filename": file_path.name,
                "processor": "docling"
            }
    
    async def ingest_pdf(self, file_path: Path) -> Dict[str, Any]:
        """
        Legacy method - redirects to ingest_document for backward compatibility.
        """
        return await self.ingest_document(file_path)
    
    async def query_with_citations(
        self,
        query: str,
        include_sources: bool = True
    ) -> CitationResult:
        """
        Query the RAG system with citation support.
        
        Args:
            query: The question to ask
            include_sources: Whether to include full source information
            
        Returns:
            CitationResult with answer and citations
        """
        try:
            start_time = datetime.utcnow()
            
            # Ensure RAG service is initialized
            if self._query_engine is None:
                await self.initialize()
                
            if self._query_engine is None:
                raise RAGServiceError("Query engine not available")
            
            # Execute query
            response = await self._query_engine.aquery(query)
            
            # Extract citations
            citations = self._extract_citations(response) if include_sources else []
            
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            
            # Clean the response to remove any thinking tags
            cleaned_answer = clean_llm_response(str(response))
            
            result = CitationResult(
                answer=cleaned_answer,
                citations=citations,
                source_nodes=response.source_nodes,
                query=query,
                processing_time=processing_time
            )
            
            logger.info(f"Query processed in {processing_time:.2f}s with {len(citations)} citations")
            return result
            
        except Exception as e:
            error_msg = str(e)
            if "ReadTimeout" in error_msg or "timeout" in error_msg.lower():
                logger.error(f"Query processing timeout: {e}")
                raise RAGServiceError(f"Query timed out - your model may be taking longer to respond. Consider using a faster model or increasing timeout.")
            else:
                logger.error(f"Query processing failed: {e}")
                raise RAGServiceError(f"Query failed: {e}")
    
    async def delete_document(self, file_hash: str) -> Dict[str, Any]:
        """
        Delete a document from the vector store by file hash.
        
        Args:
            file_hash: SHA-256 hash of the file to delete
            
        Returns:
            Dictionary with deletion results
        """
        try:
            # Get current vector store
            vector_store = await self.vector_store_manager.get_store()
            
            # Delete nodes with matching file_hash from vector store
            # This is a simplified approach - in a production system you'd want
            # more sophisticated document management
            deleted_count = await vector_store.delete_by_metadata({"file_hash": file_hash})
            
            # Recreate index to reflect changes
            if deleted_count > 0:
                self._index = await vector_store.get_or_create_index(embed_model=self.embedding_model)
                await self._setup_query_engine()
            
            result = {
                "success": True,
                "deleted_nodes": deleted_count,
                "file_hash": file_hash
            }
            
            logger.info(f"Deleted document with hash {file_hash}: {deleted_count} nodes removed")
            return result
            
        except Exception as e:
            logger.error(f"Failed to delete document {file_hash}: {e}")
            return {
                "success": False,
                "error": str(e),
                "file_hash": file_hash
            }
    
    async def list_indexed_documents(self) -> Dict[str, Any]:
        """
        List all indexed documents with metadata.
        
        Returns:
            Dictionary with document information
        """
        try:
            # Get current vector store
            vector_store = await self.vector_store_manager.get_store()
            
            # Get document metadata (this would need to be implemented in vector store)
            documents = await vector_store.list_documents()
            
            return {
                "success": True,
                "documents": documents,
                "total_count": len(documents)
            }
            
        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return {
                "success": False,
                "error": str(e),
                "documents": [],
                "total_count": 0
            }
    
    async def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index."""
        try:
            # Vector store health check
            vector_health = await self.vector_store_manager.health_check()
            
            # Index information
            index_info = {
                "index_initialized": self._index is not None,
                "query_engine_ready": self._query_engine is not None,
                "vector_store_status": vector_health
            }
            
            return {
                "success": True,
                "stats": index_info
            }
            
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check of the RAG service."""
        try:
            health_status = {
                "rag_service": "healthy",
                "llm_configured": self.llm is not None,
                "embedding_model_configured": self.embedding_model is not None,
                "pdf_processor_ready": self.pdf_processor is not None,
                "index_ready": self._index is not None,
                "query_engine_ready": self._query_engine is not None,
                "reranking_enabled": self._reranker is not None,
                "rerank_model": self.rag_config.rerank_model if self._reranker else None,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            # Check vector store health
            vector_health = await self.vector_store_manager.health_check()
            health_status["vector_store"] = vector_health
            
            # Overall health determination
            critical_components = [
                health_status["llm_configured"],
                health_status["embedding_model_configured"],
                health_status["pdf_processor_ready"],
                vector_health.get("status") == "healthy"
            ]
            
            if all(critical_components):
                health_status["status"] = "healthy"
            else:
                health_status["status"] = "degraded"
                health_status["rag_service"] = "degraded"
            
            return health_status
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "overall_status": "unhealthy",
                "rag_service": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    async def cleanup(self) -> None:
        """Cleanup RAG service resources."""
        try:
            await self.vector_store_manager.cleanup()
            self._index = None
            self._query_engine = None
            logger.info("RAG service cleanup complete")
        except Exception as e:
            logger.error(f"Error during RAG service cleanup: {e}")