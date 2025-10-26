# Semantic DOCs Search RAG

A simple Retrieval-Augmented Generation (RAG) pipeline built with Python.

## Features

- Document ingestion (PDF support)
- Text chunking with configurable chunk size
- Embedding generation using sentence transformers
- Vector storage with ChromaDB
- Query-based retrieval and generation

## Installation

1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note:** This pipeline uses OpenAI embeddings. You'll need to set your OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```
Or create a `.env` file:
```
OPENAI_API_KEY=your-api-key-here
```

## Usage

1. **Set up your OpenAI API key** (REQUIRED):
   - Get your API key from [OpenAI](https://platform.openai.com/api-keys)
   - Set it as an environment variable:
```bash
export OPENAI_API_KEY="your-api-key-here"
```
   Or create a `.env` file in the project root:
```
OPENAI_API_KEY=your-api-key-here
```

2. Place your documents in the `documents/` folder

3. Run the ingestion script to process documents:

```bash
python ingest.py
```

4. Query the RAG system:

```bash
python query.py "Your question here"
```

## Project Structure

```
rag-pipeline-test/
├── documents/          # Input documents
├── chroma_db/         # Vector database storage
├── ingest.py          # Document ingestion script
├── query.py           # Query interface
├── rag_pipeline.py    # Core RAG pipeline logic
└── requirements.txt   # Dependencies
```

