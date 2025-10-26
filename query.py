"""
Query Interface for RAG Pipeline
"""
import sys
from rag_pipeline import RAGPipeline
import chromadb

def query_rag(user_query: str, n_results: int = 3):
    """
    Query the RAG pipeline and display results
    
    Args:
        user_query: User's question
        n_results: Number of relevant chunks to retrieve
    """
    try:
        # Initialize RAG pipeline
        rag = RAGPipeline()
        
        print(f"Query: {user_query}\n")
        print("=" * 80)
        
        # Get results
        results = rag.query(user_query, n_results)
    except chromadb.errors.NotFoundError:
        print("\n❌ Error: No documents found in the database!")
        print("\nPlease run the ingestion script first:")
        print("   python ingest.py")
        print("\nMake sure you have:")
        print("1. Set your OpenAI API key (export OPENAI_API_KEY=...)")
        print("2. Added PDF files to the documents/ folder")
        print("3. Run python ingest.py to process the documents")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)
    
    # Display retrieved chunks
    print(f"\nRetrieved {len(results['chunks'])} relevant chunks:\n")
    
    for i, chunk in enumerate(results['chunks'], 1):
        print(f"{'─' * 80}")
        print(f"Chunk {i} (Source: {chunk['metadata'].get('source', 'unknown')})")
        if chunk.get('distance'):
            print(f"Similarity Distance: {chunk['distance']:.4f}")
        print(f"\n{chunk['text']}\n")
    
    # Display combined context
    print(f"\n{'─' * 80}")
    print("Combined Context:")
    print(f"{'─' * 80}")
    print(results['context'])
    print(f"{'─' * 80}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query.py 'Your question here'")
        print("Example: python query.py 'What is the main topic of the document?'")
        sys.exit(1)
    
    user_query = " ".join(sys.argv[1:])
    query_rag(user_query)

