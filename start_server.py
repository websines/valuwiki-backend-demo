#!/usr/bin/env python3
"""
Startup script for the ValuWiki RAG backend server.
Provides easy server startup with configuration validation.
"""

import sys
import os
import subprocess
import time
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

def check_environment():
    """Check if environment is properly configured."""
    print("🔍 Checking environment configuration...")
    
    # Check if .env file exists
    env_file = Path(".env")
    if not env_file.exists():
        print("❌ .env file not found. Please create one based on .env template.")
        return False
    
    # Check if upload directory exists
    upload_dir = Path("./uploads")
    if not upload_dir.exists():
        upload_dir.mkdir(parents=True, exist_ok=True)
        print("✅ Created uploads directory")
    
    print("✅ Environment configuration looks good")
    return True

def check_dependencies():
    """Check if required packages are installed."""
    print("📦 Checking dependencies...")
    
    required_packages = [
        "fastapi",
        "uvicorn", 
        "llama_index",
        "pinecone",
        "fitz",  # PyMuPDF imports as fitz
        "dotenv",  # python-dotenv imports as dotenv
        "pydantic"
    ]
    
    missing_packages = []
    
    # Package name mappings for import vs pip install
    import_names = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn", 
        "llama_index": "llama_index",
        "pinecone": "pinecone",
        "fitz": "fitz",
        "dotenv": "dotenv",
        "pydantic": "pydantic"
    }
    
    pip_names = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn[standard]", 
        "llama_index": "llama-index",
        "pinecone": "pinecone",
        "fitz": "pymupdf",
        "dotenv": "python-dotenv",
        "pydantic": "pydantic"
    }
    
    for package in required_packages:
        try:
            __import__(import_names[package])
        except ImportError:
            missing_packages.append(pip_names[package])
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("💡 Install with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed")
    return True

def test_imports():
    """Test if app can be imported successfully."""
    print("🧪 Testing application imports...")
    
    try:
        from app.main import app
        from app.config import settings
        print("✅ Application imports successful")
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def start_server():
    """Start the FastAPI server."""
    print("🚀 Starting ValuWiki RAG Backend...")
    print("📍 Server will be available at: http://localhost:8000")
    print("📖 API documentation at: http://localhost:8000/docs")
    print("❤️  Health check at: http://localhost:8000/v1/health")
    print("\n" + "="*50)
    
    try:
        # Import here to ensure all checks passed
        from app.config import settings
        
        # Start uvicorn server
        subprocess.run([
            sys.executable, "-m", "uvicorn",
            "app.main:app",
            "--host", settings.host,
            "--port", str(settings.port),
            "--reload" if settings.debug else "--no-reload",
            "--log-level", "info"
        ])
        
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Server failed to start: {e}")
        return False
    
    return True

def main():
    """Main startup function."""
    print("🎯 ValuWiki RAG Backend Startup")
    print("="*40)
    
    # Run checks
    checks = [
        check_environment,
        check_dependencies,
        test_imports
    ]
    
    for check in checks:
        if not check():
            print("\n❌ Startup checks failed. Please fix the issues above.")
            sys.exit(1)
        time.sleep(0.5)  # Brief pause for readability
    
    print("\n✅ All checks passed! Starting server...\n")
    
    # Start server
    if not start_server():
        sys.exit(1)

if __name__ == "__main__":
    main()