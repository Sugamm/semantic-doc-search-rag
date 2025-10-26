#!/bin/bash
# Setup script for RAG Pipeline

echo "🚀 Setting up RAG Pipeline..."

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create documents directory if it doesn't exist
if [ ! -d "documents" ]; then
    mkdir documents
    echo "Created documents/ directory"
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Add PDF files to the 'documents/' folder"
echo "2. Run: python ingest.py"
echo "3. Query: python query.py 'Your question here'"

