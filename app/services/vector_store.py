"""
Vector store abstraction with swappable implementations.
Currently supports Pinecone with easy extension for other vector databases.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.schema import BaseNode
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core.vector_stores.types import VectorStore as LlamaIndexVectorStore

from app.config import Settings, VectorStoreConfig

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Custom exception for vector store operations."""
    pass


class BaseVectorStore(ABC):
    """Abstract base class for vector store implementations."""
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the vector store connection."""
        pass
    
    @abstractmethod
    def get_vector_store(self) -> LlamaIndexVectorStore:
        """Get the LlamaIndex vector store instance."""
        pass
    
    @abstractmethod
    async def create_index(self, nodes: List[BaseNode], embed_model=None) -> VectorStoreIndex:
        """Create a vector store index from nodes."""
        pass
    
    @abstractmethod
    async def get_or_create_index(self, embed_model=None) -> VectorStoreIndex:
        """Get existing index or create a new empty one."""
        pass
    
    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the vector store."""
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources."""
        pass
    
    @abstractmethod
    async def delete_by_metadata(self, metadata_filter: Dict[str, Any]) -> int:
        """Delete vectors by metadata filter. Returns count of deleted items."""
        pass
    
    @abstractmethod
    async def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents with metadata."""
        pass


class PineconeVectorStoreImpl(BaseVectorStore):
    """Pinecone vector store implementation."""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self._vector_store: Optional[PineconeVectorStore] = None
        self._index: Optional[VectorStoreIndex] = None
        self._pinecone_index = None
        
    async def initialize(self) -> None:
        """Initialize Pinecone connection and create index if needed."""
        try:
            from pinecone import Pinecone, ServerlessSpec
            
            # Initialize Pinecone client with modern API
            pc = Pinecone(api_key=self.config.pinecone_api_key)
            
            # Check if index exists, create if not
            index_name = self.config.pinecone_index_name
            existing_indexes = [index_info.name for index_info in pc.list_indexes()]
            
            if index_name not in existing_indexes:
                logger.info(f"Creating Pinecone serverless index: {index_name}")
                pc.create_index(
                    name=index_name,
                    dimension=1536,  # Default dimension for most embedding models (adjust if needed)
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=self.config.pinecone_region  # Configurable serverless region
                    )
                )
                logger.info(f"Pinecone serverless index {index_name} created successfully")
                
                # Wait for index to be ready
                import time
                while not pc.describe_index(index_name).status['ready']:
                    logger.info("Waiting for index to be ready...")
                    time.sleep(1)
            
            # Get the index
            self._pinecone_index = pc.Index(index_name)
            
            # Create LlamaIndex vector store wrapper
            self._vector_store = PineconeVectorStore(
                pinecone_index=self._pinecone_index
            )
            
            logger.info("Pinecone serverless vector store initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {e}")
            raise VectorStoreError(f"Pinecone initialization failed: {e}")
    
    def get_vector_store(self) -> LlamaIndexVectorStore:
        """Get the LlamaIndex vector store instance."""
        if self._vector_store is None:
            raise VectorStoreError("Vector store not initialized. Call initialize() first.")
        return self._vector_store
    
    async def create_index(self, nodes: List[BaseNode], embed_model=None) -> VectorStoreIndex:
        """Create a vector store index from nodes."""
        if self._vector_store is None:
            await self.initialize()
        
        try:
            storage_context = StorageContext.from_defaults(
                vector_store=self._vector_store
            )
            
            self._index = VectorStoreIndex(
                nodes=nodes,
                storage_context=storage_context,
                embed_model=embed_model
            )
            
            logger.info(f"Created vector store index with {len(nodes)} nodes")
            return self._index
            
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise VectorStoreError(f"Index creation failed: {e}")
    
    async def get_or_create_index(self, embed_model=None) -> VectorStoreIndex:
        """Get existing index or create a new empty one."""
        if self._index is not None:
            return self._index
        
        if self._vector_store is None:
            await self.initialize()
        
        try:
            storage_context = StorageContext.from_defaults(
                vector_store=self._vector_store
            )
            
            # Try to load existing index
            try:
                self._index = VectorStoreIndex.from_vector_store(
                    vector_store=self._vector_store,
                    storage_context=storage_context,
                    embed_model=embed_model
                )
                logger.info("Loaded existing vector store index")
            except:
                # Create empty index if none exists
                self._index = VectorStoreIndex(
                    nodes=[],
                    storage_context=storage_context,
                    embed_model=embed_model
                )
                logger.info("Created new empty vector store index")
            
            return self._index
            
        except Exception as e:
            logger.error(f"Failed to get or create index: {e}")
            raise VectorStoreError(f"Index retrieval failed: {e}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on Pinecone."""
        try:
            if self._pinecone_index is None:
                return {
                    "status": "unhealthy",
                    "error": "Pinecone index not initialized"
                }
            
            # Get index stats
            stats = self._pinecone_index.describe_index_stats()
            
            return {
                "status": "healthy",
                "index_name": self.config.pinecone_index_name,
                "vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness
            }
            
        except Exception as e:
            logger.error(f"Pinecone health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e)
            }
    
    async def cleanup(self) -> None:
        """Cleanup Pinecone resources."""
        try:
            self._vector_store = None
            self._index = None
            self._pinecone_index = None
            logger.info("Pinecone resources cleaned up")
        except Exception as e:
            logger.error(f"Error during Pinecone cleanup: {e}")
    
    async def delete_by_metadata(self, metadata_filter: Dict[str, Any]) -> int:
        """Delete vectors by metadata filter."""
        try:
            await self.initialize()
            if not self._pinecone_index:
                raise VectorStoreError("Pinecone index not initialized")
            
            # Get index stats to check if index has any vectors
            stats = self._pinecone_index.describe_index_stats()
            
            logger.info(f"Pinecone delete stats: total_vector_count={stats.total_vector_count}")
            
            # If index is completely empty, nothing to delete
            if stats.total_vector_count == 0:
                logger.info("No vectors found in index - nothing to delete")
                return 0
            
            # Get dimension - should be available since we have vectors
            dimension = getattr(stats, 'dimensions', None) or 768  # Default to 768 if not available
            
            # Query to find matching vectors first
            query_response = self._pinecone_index.query(
                vector=[0.0] * dimension,  # Dummy vector
                filter=metadata_filter,
                top_k=10000,  # Get as many as possible
                include_metadata=True
            )
            
            # Extract IDs to delete
            ids_to_delete = [match['id'] for match in query_response.matches]
            
            if ids_to_delete:
                # Delete the vectors
                delete_response = self._pinecone_index.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} vectors with filter {metadata_filter}")
                return len(ids_to_delete)
            else:
                logger.info(f"No vectors found matching filter {metadata_filter}")
                return 0
                
        except Exception as e:
            logger.error(f"Error deleting vectors by metadata: {e}")
            raise VectorStoreError(f"Failed to delete vectors: {e}")
    
    async def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents with metadata."""
        try:
            await self.initialize()
            if not self._pinecone_index:
                raise VectorStoreError("Pinecone index not initialized")
            
            # Get index stats to check if index has any vectors
            stats = self._pinecone_index.describe_index_stats()
            
            logger.info(f"Pinecone index stats: total_vector_count={stats.total_vector_count}")
            
            # If index is completely empty, return empty list
            if stats.total_vector_count == 0:
                logger.info("No vectors found in index - returning empty document list")
                return []
            
            # Get dimension - should be available since we have vectors
            dimension = getattr(stats, 'dimensions', None) or 768  # Default to 768 if not available
            
            # Query with empty filter to get all vectors (limited sample)
            query_response = self._pinecone_index.query(
                vector=[0.0] * dimension,
                top_k=1000,  # Sample of vectors
                include_metadata=True,
                filter={}
            )
            
            # Extract unique documents based on file_hash
            documents = {}
            for match in query_response.matches:
                metadata = match.get('metadata', {})
                file_hash = metadata.get('file_hash')
                if file_hash and file_hash not in documents:
                    documents[file_hash] = {
                        'file_hash': file_hash,
                        'filename': metadata.get('filename', 'Unknown'),
                        'total_pages': metadata.get('total_pages', 0),
                        'author': metadata.get('author'),
                        'title': metadata.get('title'),
                        'processing_timestamp': metadata.get('processing_timestamp')
                    }
            
            return list(documents.values())
            
        except Exception as e:
            logger.error(f"Error listing documents: {e}")
            raise VectorStoreError(f"Failed to list documents: {e}")


class ChromaVectorStoreImpl(BaseVectorStore):
    """Chroma vector store implementation (placeholder for future use)."""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self._vector_store: Optional[LlamaIndexVectorStore] = None
        self._index: Optional[VectorStoreIndex] = None
    
    async def initialize(self) -> None:
        """Initialize Chroma connection."""
        # TODO: Implement Chroma initialization
        raise NotImplementedError("Chroma implementation coming soon")
    
    def get_vector_store(self) -> LlamaIndexVectorStore:
        """Get the LlamaIndex vector store instance."""
        raise NotImplementedError("Chroma implementation coming soon")
    
    async def create_index(self, nodes: List[BaseNode]) -> VectorStoreIndex:
        """Create a vector store index from nodes."""
        raise NotImplementedError("Chroma implementation coming soon")
    
    async def get_or_create_index(self) -> VectorStoreIndex:
        """Get existing index or create a new empty one."""
        raise NotImplementedError("Chroma implementation coming soon")
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on Chroma."""
        return {
            "status": "not_implemented",
            "message": "Chroma implementation coming soon"
        }
    
    async def cleanup(self) -> None:
        """Cleanup Chroma resources."""
        pass
    
    async def delete_by_metadata(self, metadata_filter: Dict[str, Any]) -> int:
        """Delete vectors by metadata filter."""
        raise NotImplementedError("Chroma implementation coming soon")
    
    async def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents with metadata."""
        raise NotImplementedError("Chroma implementation coming soon")


class VectorStoreManager:
    """Manager class for vector store operations."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.config = settings.vector_store_config
        self._store: Optional[BaseVectorStore] = None
    
    def _create_store(self) -> BaseVectorStore:
        """Create appropriate vector store based on configuration."""
        if self.config.type == "pinecone":
            return PineconeVectorStoreImpl(self.config)
        elif self.config.type == "chroma":
            return ChromaVectorStoreImpl(self.config)
        else:
            raise VectorStoreError(f"Unsupported vector store type: {self.config.type}")
    
    async def get_store(self) -> BaseVectorStore:
        """Get initialized vector store instance."""
        if self._store is None:
            self._store = self._create_store()
            await self._store.initialize()
        return self._store
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the active vector store."""
        try:
            store = await self.get_store()
            health = await store.health_check()
            health["vector_store_type"] = self.config.type
            return health
        except Exception as e:
            return {
                "status": "unhealthy",
                "vector_store_type": self.config.type,
                "error": str(e)
            }
    
    async def cleanup(self) -> None:
        """Cleanup vector store resources."""
        if self._store:
            await self._store.cleanup()
            self._store = None