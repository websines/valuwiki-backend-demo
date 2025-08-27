"""
Custom OpenAI-compatible classes to support any model names.
Bypasses LlamaIndex's hardcoded model name validation for both embeddings and LLMs.
"""

import logging
from typing import List, Any, Optional, Dict, Sequence
import httpx
import asyncio

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.core.base.llms.types import (
    LLMMetadata,
    CompletionResponse,
    CompletionResponseGen,
    ChatMessage as LlamaChatMessage,
    ChatResponse,
    ChatResponseGen,
    MessageRole,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr

logger = logging.getLogger(__name__)


class CustomOpenAIEmbedding(BaseEmbedding):
    """
    Custom OpenAI-compatible embedding class that supports any model name.
    Bypasses the hardcoded model validation in LlamaIndex's OpenAIEmbedding.
    """
    
    api_base: str = Field(description="API base URL for OpenAI-compatible service")
    api_key: str = Field(description="API key for authentication")
    model_name: str = Field(description="Name of the embedding model")
    max_retries: int = Field(default=3, description="Maximum number of retries for API calls")
    timeout: float = Field(default=120.0, description="Request timeout in seconds")
    
    _client: httpx.AsyncClient = PrivateAttr()
    _sync_client: httpx.Client = PrivateAttr()
    
    def __init__(
        self,
        api_base: str,
        api_key: str = "not-needed-for-local",
        model_name: str = "granite-embedding",
        max_retries: int = 3,
        timeout: float = 120.0,
        **kwargs: Any,
    ):
        super().__init__(
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )
        
        # Initialize HTTP clients
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        
        self._client = httpx.AsyncClient(
            base_url=api_base,
            headers=headers,
            timeout=timeout,
        )
        
        self._sync_client = httpx.Client(
            base_url=api_base,
            headers=headers,
            timeout=timeout,
        )
    
    @classmethod
    def class_name(cls) -> str:
        return "CustomOpenAIEmbedding"
    
    def _get_query_embedding(self, query: str) -> List[float]:
        """Get embedding for a single query synchronously."""
        return self._get_embeddings([query])[0]
    
    def _get_text_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text synchronously."""
        return self._get_embeddings([text])[0]
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts synchronously."""
        try:
            response = self._sync_client.post(
                "/embeddings",
                json={
                    "input": texts,
                    "model": self.model_name,
                    "encoding_format": "float"
                }
            )
            response.raise_for_status()
            
            data = response.json()
            
            if "data" not in data:
                raise ValueError(f"Invalid response format: {data}")
            
            # Sort by index to maintain order
            embeddings_data = sorted(data["data"], key=lambda x: x["index"])
            embeddings = [item["embedding"] for item in embeddings_data]
            
            logger.debug(f"Generated {len(embeddings)} embeddings with model {self.model_name}")
            return embeddings
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error getting embeddings: {e.response.status_code} - {e.response.text}")
            raise EmbeddingServiceError(f"Embedding API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Error getting embeddings: {str(e)}")
            raise EmbeddingServiceError(f"Failed to get embeddings: {str(e)}")
    
    async def _aget_query_embedding(self, query: str) -> List[float]:
        """Get embedding for a single query asynchronously."""
        embeddings = await self._aget_embeddings([query])
        return embeddings[0]
    
    async def _aget_text_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text asynchronously."""
        embeddings = await self._aget_embeddings([text])
        return embeddings[0]
    
    async def _aget_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts asynchronously."""
        try:
            response = await self._client.post(
                "/embeddings",
                json={
                    "input": texts,
                    "model": self.model_name,
                    "encoding_format": "float"
                }
            )
            response.raise_for_status()
            
            data = response.json()
            
            if "data" not in data:
                raise ValueError(f"Invalid response format: {data}")
            
            # Sort by index to maintain order
            embeddings_data = sorted(data["data"], key=lambda x: x["index"])
            embeddings = [item["embedding"] for item in embeddings_data]
            
            logger.debug(f"Generated {len(embeddings)} embeddings with model {self.model_name}")
            return embeddings
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error getting embeddings: {e.response.status_code} - {e.response.text}")
            raise EmbeddingServiceError(f"Embedding API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Error getting embeddings: {str(e)}")
            raise EmbeddingServiceError(f"Failed to get embeddings: {str(e)}")
    
    def __del__(self):
        """Clean up HTTP clients."""
        try:
            if hasattr(self, '_client'):
                asyncio.create_task(self._client.aclose())
            if hasattr(self, '_sync_client'):
                self._sync_client.close()
        except Exception:
            # Ignore cleanup errors
            pass


class EmbeddingServiceError(Exception):
    """Custom exception for embedding operations."""
    pass


class CustomOpenAILLM(LLM):
    """
    Custom OpenAI-compatible LLM class that supports any model name.
    Bypasses the hardcoded model validation in LlamaIndex's OpenAI class.
    """
    
    api_base: str = Field(description="API base URL for OpenAI-compatible service")
    api_key: str = Field(description="API key for authentication")
    model_name: str = Field(description="Name of the LLM model")
    temperature: float = Field(default=0.1, description="Temperature for sampling")
    max_tokens: int = Field(default=1000, description="Maximum tokens to generate")
    max_retries: int = Field(default=3, description="Maximum number of retries for API calls")
    timeout: float = Field(default=120.0, description="Request timeout in seconds")
    
    _client: httpx.AsyncClient = PrivateAttr()
    _sync_client: httpx.Client = PrivateAttr()
    
    def __init__(
        self,
        api_base: str,
        api_key: str = "not-needed-for-local",
        model_name: str = "qwen2.5-vl",
        temperature: float = 0.1,
        max_tokens: int = 1000,
        max_retries: int = 3,
        timeout: float = 120.0,  # Increased to 2 minutes for thinking models
        **kwargs: Any,
    ):
        super().__init__(
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )
        
        # Initialize HTTP clients
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        
        self._client = httpx.AsyncClient(
            base_url=api_base,
            headers=headers,
            timeout=timeout,
        )
        
        self._sync_client = httpx.Client(
            base_url=api_base,
            headers=headers,
            timeout=timeout,
        )
    
    @classmethod
    def class_name(cls) -> str:
        return "CustomOpenAILLM"
    
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=32768,  # Default context window
            num_output=self.max_tokens,
            is_chat_model=True,
            model_name=self.model_name,
        )
    
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        """Complete a prompt synchronously."""
        messages = [{"role": "user", "content": prompt}]
        response = self._make_request(messages, **kwargs)
        
        return CompletionResponse(
            text=response.get("choices", [{}])[0].get("message", {}).get("content", ""),
            raw=response
        )
    
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        """Stream complete a prompt."""
        # For simplicity, just return the complete response
        # In a full implementation, you'd handle streaming
        response = self.complete(prompt, **kwargs)
        yield response
    
    def chat(self, messages: Sequence[LlamaChatMessage], **kwargs: Any) -> ChatResponse:
        """Chat with the model synchronously."""
        # Convert LlamaIndex ChatMessage to OpenAI format
        openai_messages = []
        for msg in messages:
            openai_messages.append({
                "role": msg.role.value if hasattr(msg.role, 'value') else str(msg.role),
                "content": msg.content
            })
        
        response = self._make_request(openai_messages, **kwargs)
        
        choice = response.get("choices", [{}])[0]
        message_content = choice.get("message", {}).get("content", "")
        
        return ChatResponse(
            message=LlamaChatMessage(
                role=MessageRole.ASSISTANT,
                content=message_content
            ),
            raw=response
        )
    
    def stream_chat(self, messages: Sequence[LlamaChatMessage], **kwargs: Any) -> ChatResponseGen:
        """Stream chat with the model."""
        # For simplicity, just return the chat response
        # In a full implementation, you'd handle streaming
        response = self.chat(messages, **kwargs)
        yield response
    
    async def acomplete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        """Complete a prompt asynchronously."""
        messages = [{"role": "user", "content": prompt}]
        response = await self._amake_request(messages, **kwargs)
        
        return CompletionResponse(
            text=response.get("choices", [{}])[0].get("message", {}).get("content", ""),
            raw=response
        )
    
    async def astream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        """Stream complete a prompt asynchronously."""
        response = await self.acomplete(prompt, **kwargs)
        yield response
    
    async def achat(self, messages: Sequence[LlamaChatMessage], **kwargs: Any) -> ChatResponse:
        """Chat with the model asynchronously."""
        # Convert LlamaIndex ChatMessage to OpenAI format
        openai_messages = []
        for msg in messages:
            openai_messages.append({
                "role": msg.role.value if hasattr(msg.role, 'value') else str(msg.role),
                "content": msg.content
            })
        
        response = await self._amake_request(openai_messages, **kwargs)
        
        choice = response.get("choices", [{}])[0]
        message_content = choice.get("message", {}).get("content", "")
        
        return ChatResponse(
            message=LlamaChatMessage(
                role=MessageRole.ASSISTANT,
                content=message_content
            ),
            raw=response
        )
    
    async def astream_chat(self, messages: Sequence[LlamaChatMessage], **kwargs: Any) -> ChatResponseGen:
        """Stream chat with the model asynchronously."""
        response = await self.achat(messages, **kwargs)
        yield response
    
    def _make_request(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        """Make synchronous request to OpenAI-compatible API."""
        try:
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            
            response = self._sync_client.post("/chat/completions", json=payload)
            response.raise_for_status()
            
            json_response = response.json()
            logger.debug(f"Sync LLM response received: {type(json_response)}")
            return json_response
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error in sync LLM request: {e.response.status_code} - {e.response.text}")
            raise EmbeddingServiceError(f"LLM API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Error in sync LLM request: {type(e).__name__}: {str(e)}")
            logger.error(f"Exception details: {repr(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise EmbeddingServiceError(f"Failed to complete LLM request: {type(e).__name__}: {str(e)}")
    
    async def _amake_request(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]:
        """Make asynchronous request to OpenAI-compatible API."""
        try:
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            
            response = await self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            
            json_response = response.json()
            logger.debug(f"LLM response received: {type(json_response)}")
            return json_response
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error in LLM request: {e.response.status_code} - {e.response.text}")
            raise EmbeddingServiceError(f"LLM API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Error in async LLM request: {type(e).__name__}: {str(e)}")
            logger.error(f"Exception details: {repr(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise EmbeddingServiceError(f"Failed to complete LLM request: {type(e).__name__}: {str(e)}")
    
    def __del__(self):
        """Clean up HTTP clients."""
        try:
            if hasattr(self, '_client'):
                asyncio.create_task(self._client.aclose())
            if hasattr(self, '_sync_client'):
                self._sync_client.close()
        except Exception:
            # Ignore cleanup errors
            pass