"""
Document Ingestion Script
Processes documents and stores them in the RAG pipeline
"""
import os
import sys
from PyPDF2 import PdfReader
from rag_pipeline import RAGPipeline

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from a PDF file
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text as a string
    """
    reader = PdfReader(pdf_path)
    text = ""
    
    for page in reader.pages:
        text += page.extract_text() + "\n"
    
    return text

def ingest_documents(documents_dir: str = "documents"):
    """
    Ingest all documents from the documents directory
    
    Args:
        documents_dir: Directory containing documents to ingest
    """
    # Check if documents directory exists
    if not os.path.exists(documents_dir):
        print(f"Directory '{documents_dir}' does not exist. Creating it...")
        os.makedirs(documents_dir)
        print(f"Please add PDF files to '{documents_dir}' and run this script again.")
        return
    
    # Get all PDF files
    pdf_files = [f for f in os.listdir(documents_dir) if f.endswith('.pdf')]
    
    if not pdf_files:
        print(f"No PDF files found in '{documents_dir}'")
        return
    
    print(f"Found {len(pdf_files)} PDF file(s)")
    
    # Check for OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("\n❌ Error: OPENAI_API_KEY environment variable is not set!")
        print("\nPlease set your OpenAI API key:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        print("\nOr create a .env file with:")
        print("  OPENAI_API_KEY=your-api-key-here")
        print("\nGet your API key from: https://platform.openai.com/api-keys")
        sys.exit(1)
    
    print(f"\n✅ OpenAI API key found")
    
    # Initialize RAG pipeline
    rag = RAGPipeline(chunk_size=500, chunk_overlap=50)
    
    # Extract text from PDFs
    documents = []
    metadatas = []
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(documents_dir, pdf_file)
        print(f"Processing: {pdf_file}")
        
        try:
            text = extract_text_from_pdf(pdf_path)
            documents.append(text)
            metadatas.append({'source': pdf_file})
            print(f"  Extracted {len(text)} characters")
        except Exception as e:
            print(f"  Error processing {pdf_file}: {e}")
    
    if documents:
        # Chunk documents
        print("\nChunking documents...")
        chunks = rag.chunk_documents(documents, metadatas)
        print(f"Created {len(chunks)} chunks")
        
        # Store in vector database
        print("\nStoring in vector database...")
        rag.store_documents(chunks)
        
        print(f"\n✅ Successfully ingested {len(documents)} document(s)")

if __name__ == "__main__":
    ingest_documents()

