#!/usr/bin/env python3
"""
Test script for ValuWiki RAG Backend API.
Tests basic functionality without requiring external dependencies.
"""

import sys
import json
import time
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_configuration():
    """Test configuration loading."""
    print("🔧 Testing configuration...")
    
    try:
        from app.config import settings
        
        # Test basic settings
        assert settings.app_name
        assert settings.openai_api_base
        assert settings.llm_model_name
        assert settings.embedding_model_name
        
        print(f"✅ Configuration loaded successfully")
        print(f"   - App: {settings.app_name}")
        print(f"   - LLM Model: {settings.llm_model_name}")
        print(f"   - API Base: {settings.openai_api_base}")
        print(f"   - Vector Store: {settings.vector_store_type}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_services_import():
    """Test service imports."""
    print("\n📦 Testing service imports...")
    
    try:
        from app.services.rag_service import RAGService
        from app.services.vector_store import VectorStoreManager
        from app.services.pdf_processor import PDFProcessor
        
        print("✅ All services imported successfully")
        return True
        
    except Exception as e:
        print(f"❌ Service import failed: {e}")
        return False

def test_app_creation():
    """Test FastAPI app creation."""
    print("\n🌐 Testing FastAPI app creation...")
    
    try:
        from app.main import app
        
        # Check if app has required endpoints
        routes = [route.path for route in app.routes]
        expected_routes = ["/", "/v1/health", "/v1/chat/completions", "/v1/ingest"]
        
        for expected_route in expected_routes:
            if expected_route not in routes:
                print(f"❌ Missing route: {expected_route}")
                return False
        
        print("✅ FastAPI app created with all expected routes")
        print(f"   - Total routes: {len(routes)}")
        
        return True
        
    except Exception as e:
        print(f"❌ App creation test failed: {e}")
        return False

def test_pydantic_models():
    """Test Pydantic model validation."""
    print("\n📊 Testing Pydantic models...")
    
    try:
        from app.main import (
            ChatMessage, 
            ChatCompletionRequest, 
            ChatCompletionResponse,
            IngestResponse,
            HealthResponse
        )
        
        # Test ChatMessage
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        
        # Test ChatCompletionRequest
        req = ChatCompletionRequest(
            messages=[msg],
            temperature=0.5
        )
        assert len(req.messages) == 1
        assert req.temperature == 0.5
        
        print("✅ Pydantic models working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Pydantic model test failed: {e}")
        return False

def test_dependencies():
    """Test FastAPI dependencies."""
    print("\n🔗 Testing dependencies...")
    
    try:
        from app.dependencies import get_settings
        from app.config import Settings
        
        # Test settings dependency
        settings = get_settings()
        assert isinstance(settings, Settings)
        
        print("✅ Dependencies working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Dependency test failed: {e}")
        return False

def create_sample_test_file():
    """Create a sample test PDF for API testing."""
    print("\n📄 Creating sample test file...")
    
    try:
        # Create a minimal test file (not a real PDF, but for basic testing)
        test_file = Path("test_sample.txt")
        test_file.write_text("This is a test document for API validation.\n\nIt contains some sample text to verify the ingestion process works correctly.")
        
        print(f"✅ Created sample test file: {test_file}")
        return test_file
        
    except Exception as e:
        print(f"❌ Failed to create test file: {e}")
        return None

def test_api_responses():
    """Test API response formats."""
    print("\n🔍 Testing API response formats...")
    
    try:
        from app.main import ChatCompletionResponse, Citation
        
        # Test response creation
        response = ChatCompletionResponse(
            id="test-123",
            created=int(time.time()),
            model="qwen2.5-vl",
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Test response"},
                    "finish_reason": "stop"
                }
            ],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        )
        
        # Convert to dict and back to test serialization
        response_dict = response.model_dump()
        assert response_dict["id"] == "test-123"
        assert response_dict["model"] == "qwen2.5-vl"
        
        print("✅ API response formats working correctly")
        return True
        
    except Exception as e:
        print(f"❌ API response test failed: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("🧪 ValuWiki RAG Backend - Component Tests")
    print("="*50)
    
    tests = [
        test_configuration,
        test_services_import,
        test_app_creation,
        test_pydantic_models,
        test_dependencies,
        test_api_responses
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
            failed += 1
        
        time.sleep(0.5)  # Brief pause for readability
    
    print("\n" + "="*50)
    print(f"📊 Test Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! The backend is ready to run.")
        
        # Create sample test file for manual testing
        test_file = create_sample_test_file()
        
        print("\n💡 Next steps:")
        print("   1. Start the server: python start_server.py")
        print("   2. Check health: curl http://localhost:8000/v1/health")
        print("   3. View docs: http://localhost:8000/docs")
        
        if test_file:
            print(f"   4. Test with sample file: {test_file}")
        
        return True
    else:
        print("❌ Some tests failed. Please fix the issues above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)