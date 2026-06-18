#!/bin/bash

# Start the Self-Healing RAG Backend (macOS / Linux)
echo "🔧 Starting Self-Healing RAG Backend..."

cd "$(dirname "$0")"

# Create virtual environment if missing
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
source .venv/bin/activate

# Install dependencies if FastAPI is not present
if ! python -c "import fastapi" 2>/dev/null; then
    echo "📦 Installing dependencies (this may take a while)..."
    pip install -r requirements.txt
fi

# Warn if .env is missing
if [ ! -f ".env" ]; then
    echo "⚠️  Warning: .env not found. Copy .env.example to .env and add OPENAI_API_KEY."
fi

echo "✅ Backend starting on http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"
python api_server.py
