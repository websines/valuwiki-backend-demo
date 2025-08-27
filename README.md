# ValuWiki RAG Backend

A production-ready RAG (Retrieval-Augmented Generation) application backend built with FastAPI and LlamaIndex, featuring citation support and OpenAI-compatible endpoints.

### 1. Environment Setup

```bash
# Copy environment template
cp .env .env.local

# Edit configuration
nano .env
```

Configure your settings:
- Update `PINECONE_API_KEY` (get from Pinecone console)
- Set `PINECONE_REGION` (us-east-1, us-west-2, or eu-west-1 for serverless)
- Ensure your local LLM is running on `localhost:1234/v1`
- Adjust other settings as needed

### 2. Install Dependencies

```bash
# Create virtual environment (user will install packages)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install packages
pip install -r requirements.txt
```

### 3. Run the Server

```bash
# From demo-backend directory
python -m app.main

# Or with uvicorn directly
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### Core Endpoints

#### Health Check
```bash
GET /v1/health
```

#### Document Ingestion
```bash
POST /v1/ingest
Content-Type: multipart/form-data

# Form data with PDF file
```

#### Chat Completions (OpenAI-Compatible)
```bash
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "qwen2.5-vl",
  "messages": [
    {"role": "user", "content": "What is the main topic of the document?"}
  ],
  "include_citations": true
}
```

#### List Models
```bash
GET /v1/models
```

#### System Statistics
```bash
GET /v1/stats
```

### Example Usage

#### 1. Ingest a PDF Document
```bash
curl -X POST "http://localhost:8000/v1/ingest" \
  -F "file=@document.pdf"
```

#### 2. Query with Citations
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-vl",
    "messages": [
      {"role": "user", "content": "What are the key findings?"}
    ],
    "include_citations": true
  }'
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_BASE` | OpenAI-compatible API base URL | `http://localhost:1234/v1` |
| `LLM_MODEL_NAME` | LLM model name | `qwen2.5-vl` |
| `EMBEDDING_MODEL_NAME` | Embedding model name | `nomic-text-embed` |
| `PINECONE_API_KEY` | Pinecone API key | Required |
| `PINECONE_INDEX_NAME` | Pinecone index name | `valuwiki-rag-index` |
| `PINECONE_REGION` | Pinecone serverless region | `us-east-1` |
| `CITATION_CHUNK_SIZE` | Citation chunk size | `512` |
| `SIMILARITY_TOP_K` | Chunks retrieved before re-ranking | `10` |
| `ENABLE_RERANKING` | Enable re-ranking for better results | `true` |
| `RERANK_TOP_K` | Final chunks after re-ranking | `5` |
| `RERANK_MODEL` | Re-ranking model | `BAAI/bge-reranker-base` |

### Vector Store Options

Currently supports **Pinecone** with easy extension for other stores:

```env
# Pinecone Serverless (default)
VECTOR_STORE_TYPE=pinecone
PINECONE_API_KEY=your-key-here
PINECONE_REGION=us-east-1

# Future: Chroma support
# VECTOR_STORE_TYPE=chroma
# CHROMA_PERSIST_DIRECTORY=./chroma_db
```

## Architecture

### Components

1. **FastAPI Application** (`app/main.py`)
   - OpenAI-compatible endpoints
   - Request/response validation
   - Error handling and logging

2. **RAG Service** (`app/services/rag_service.py`)
   - CitationQueryEngine integration
   - Document ingestion pipeline
   - Query processing with citations

3. **PDF Processor** (`app/services/pdf_processor.py`)
   - PyMuPDF-based text extraction
   - Semantic chunking with LlamaIndex
   - Rich metadata extraction

4. **Vector Store** (`app/services/vector_store.py`)
   - Pinecone integration
   - Swappable vector store design
   - Health monitoring

5. **Configuration** (`app/config.py`)
   - Pydantic Settings management
   - Environment-based configuration
   - Type-safe settings

### Data Flow

1. **Document Ingestion**:
   PDF → PyMuPDF → Semantic Chunks → Embeddings → Vector Store

2. **Query Processing**:
   Query → Vector Search → Citation Creation → LLM Response → Formatted Output

## Re-ranking for Better Results

The system uses **two-stage retrieval** for improved accuracy:

1. **Vector Search**: Retrieves 10 semantically similar chunks
2. **Re-ranking**: Re-scores and selects top 5 most relevant chunks

### Re-ranking Models

| Model | Description | Performance |
|-------|-------------|-------------|
| `BAAI/bge-reranker-base` | Balanced performance (default) | Fast, good quality |
| `BAAI/bge-reranker-large` | Higher accuracy | Slower, better quality |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Lightweight option | Fastest |

### Configuration

```env
ENABLE_RERANKING=true
SIMILARITY_TOP_K=10      # Initial retrieval
RERANK_TOP_K=5           # Final selection
RERANK_MODEL=BAAI/bge-reranker-base
```

## Citation System

The system provides **numbered citations** with source attribution:

```json
{
  "answer": "The key finding is improved performance [1]. Additional benefits include cost reduction [2].",
  "citations": [
    {
      "citation_number": 1,
      "text_snippet": "Our results show a 25% improvement in performance...",
      "source_metadata": {
        "filename": "research.pdf",
        "page_number": 5,
        "title": "Performance Analysis"
      }
    }
  ]
}
```

## Development

### Project Structure

```
demo-backend/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration management
│   ├── dependencies.py      # FastAPI dependencies
│   └── services/
│       ├── __init__.py
│       ├── rag_service.py   # Core RAG logic
│       ├── vector_store.py  # Vector store abstraction
│       └── pdf_processor.py # PDF processing
├── .env                     # Environment configuration
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

### Adding New Vector Stores

1. Implement `BaseVectorStore` in `vector_store.py`
2. Add configuration options in `config.py`
3. Update `VectorStoreManager` factory method

### Adding New Document Types

1. Create processor class similar to `PDFProcessor`
2. Integrate with `RAGService.ingest_*` methods
3. Update file validation in dependencies

## Monitoring

### Health Endpoints

- `/v1/health` - Comprehensive system health
- `/v1/stats` - Index statistics and metrics

### Logging

Structured logging with request/response timing:
```
2024-01-01 10:00:00 - app.main - INFO - Request: POST /v1/chat/completions
2024-01-01 10:00:01 - app.main - INFO - Response: 200 in 0.8542s
```

## Production Deployment

### Docker Support (Coming Soon)

```dockerfile
FROM python:3.11-slim
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app/ ./app/
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Scaling Considerations

- Use Redis for caching query results
- Implement connection pooling for Pinecone
- Add rate limiting for API endpoints
- Monitor embedding API usage

## Troubleshooting

### Common Issues

1. **Pinecone Connection Failed**
   - Check API key and environment settings
   - Verify index exists or can be created

2. **Local LLM Not Responding**
   - Ensure LLM server is running on `localhost:1234/v1`
   - Check model names match configuration

3. **PDF Processing Errors**
   - Verify file is valid PDF
   - Check file size limits
   - Ensure sufficient disk space

### Debug Mode

Enable debug logging:
```env
DEBUG=true
```

This provides detailed logging for troubleshooting issues.

## License

MIT License - see LICENSE file for details.# valuwiki-backend-demo
