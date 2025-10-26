#!/bin/bash
# Quick setup verification script

echo "🔍 Checking RAG Pipeline setup..."
echo ""

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo "✅ Virtual environment found"
else
    echo "❌ Virtual environment not found. Run: python3 -m venv venv"
    exit 1
fi

# Check if OpenAI API key is set
source venv/bin/activate
if [ -n "$OPENAI_API_KEY" ]; then
    echo "✅ OPENAI_API_KEY is set"
else
    echo "⚠️  OPENAI_API_KEY is not set"
    echo "   You can set it with: export OPENAI_API_KEY='your-key-here'"
    echo "   Or create a .env file with your API key"
fi

# Check if documents exist
if [ -d "documents" ] && [ "$(ls -A documents/*.pdf 2>/dev/null)" ]; then
    pdf_count=$(ls -1 documents/*.pdf 2>/dev/null | wc -l)
    echo "✅ Found $pdf_count PDF file(s) in documents/ folder"
else
    echo "⚠️  No PDF files found in documents/ folder"
fi

# Check if database exists
if [ -d "chroma_db" ]; then
    echo "✅ Vector database (chroma_db/) exists"
    echo ""
    echo "🎉 Setup looks good! You can now query the RAG system:"
    echo "   python query.py 'Your question here'"
else
    echo "ℹ️  Vector database not created yet"
    echo ""
    echo "📝 Next steps:"
    echo "   1. Set your OpenAI API key: export OPENAI_API_KEY='your-key'"
    echo "   2. Run ingestion: python ingest.py"
    echo "   3. Query the system: python query.py 'Your question'"
fi

echo ""

