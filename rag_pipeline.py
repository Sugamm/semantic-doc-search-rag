"""
Simple RAG Pipeline Implementation
"""
import os
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import chromadb
from chromadb.config import Settings
from openai import OpenAI
from dotenv import load_dotenv
import hashlib

# Load environment variables from .env file
load_dotenv()

class RAGPipeline:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, openai_api_key: str = None):
        """
        Initialize the RAG Pipeline
        
        Args:
            chunk_size: Size of text chunks in characters
            chunk_overlap: Overlap between chunks
            openai_api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Initialize OpenAI client for embeddings
        self.openai_client = OpenAI(api_key=openai_api_key or os.getenv('OPENAI_API_KEY'))
        self.embedding_model = "text-embedding-3-small"
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        
    def chunk_documents(self, documents: List[str], metadatas: List[Dict] = None) -> List[Dict]:
        """
        Split documents into chunks
        
        Args:
            documents: List of document texts
            metadatas: Optional list of metadata for each document
            
        Returns:
            List of chunk dictionaries with text, embeddings, and metadata
        """
        if metadatas is None:
            metadatas = [{}] * len(documents)
            
        all_chunks = []
        for doc_idx, (doc_text, metadata) in enumerate(zip(documents, metadatas)):
            # Convert to langchain Document
            langchain_doc = Document(page_content=doc_text, metadata=metadata)
            
            # Split into chunks
            chunks = self.text_splitter.split_documents([langchain_doc])
            
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append({
                    'text': chunk.page_content,
                    'metadata': {**chunk.metadata, 'chunk_id': f'{doc_idx}_{chunk_idx}'}
                })
        
        return all_chunks
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for texts using OpenAI
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding vectors
        """
        # Use OpenAI embeddings API
        embeddings = []
        batch_size = 100  # Process in batches
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=batch
            )
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
            print(f"Generated embeddings for {min(i + batch_size, len(texts))}/{len(texts)} texts")
        
        return embeddings
    
    def store_documents(self, chunks: List[Dict], collection_name: str = "documents"):
        """
        Store document chunks with embeddings in ChromaDB
        
        Args:
            chunks: List of chunk dictionaries
            collection_name: Name of the collection to store documents
        """
        # Get or create collection
        collection = self.client.get_or_create_collection(name=collection_name)
        
        # Generate embeddings
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.generate_embeddings(texts)
        
        # Prepare data for ChromaDB
        ids = [chunk['metadata'].get('chunk_id', str(i)) for i, chunk in enumerate(chunks)]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        # Add documents to collection
        collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Stored {len(chunks)} chunks in collection '{collection_name}'")
    
    def retrieve_relevant_chunks(self, query: str, n_results: int = 3, collection_name: str = "documents") -> List[Dict]:
        """
        Retrieve relevant document chunks for a query
        
        Args:
            query: User query
            n_results: Number of results to retrieve
            collection_name: Name of the collection to search
            
        Returns:
            List of relevant chunks with text and metadata
        """
        # Get collection
        collection = self.client.get_collection(name=collection_name)
        
        # Generate query embedding using OpenAI
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=[query]
        )
        query_embedding = response.data[0].embedding
        
        # Search for similar documents
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        # Format results
        retrieved_chunks = []
        if results['documents'] and len(results['documents']) > 0:
            for i in range(len(results['documents'][0])):
                retrieved_chunks.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else None
                })
        
        return retrieved_chunks
    
    def query(self, user_query: str, n_results: int = 3) -> Dict:
        """
        Query the RAG pipeline
        
        Args:
            user_query: User query
            n_results: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary containing query, retrieved chunks, and context
        """
        # Retrieve relevant chunks
        chunks = self.retrieve_relevant_chunks(user_query, n_results)
        
        # Combine chunk texts into context
        context = "\n\n".join([chunk['text'] for chunk in chunks])
        
        return {
            'query': user_query,
            'chunks': chunks,
            'context': context
        }

