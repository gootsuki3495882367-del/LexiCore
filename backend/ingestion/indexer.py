"""
LexiCore Ingestion & Indexing Pipeline
----------------------------------------
Cloud-Scale Architecture using Pinecone Vector DB.
Supports scaling to millions of legal documents.
"""

import os
import logging
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core import StorageContext, VectorStoreIndex
from pinecone import Pinecone

logger = logging.getLogger("LexiCore.Indexer")

def get_vector_store():
    """
    Connect to Pinecone Cloud Vector Database.
    Requires PINECONE_API_KEY environment variable.
    """
    # 1. Detect API Key
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        logger.error("PINECONE_API_KEY not found. Cannot connect to Cloud Vector DB.")
        raise ValueError("Missing PINECONE_API_KEY")

    # 2. Initialize Pinecone Client
    pc = Pinecone(api_key=api_key)
    
    # Defaults to 'lexicore-index', can be overridden
    index_name = os.getenv("PINECONE_INDEX_NAME", "lexicore-index")

    # Optional: Automatically create index if it doesn't exist
    # (Requires ServerlessSpec, omitted here for simplicity; assuming index is pre-created or will handle elsewhere if needed)
    
    # 3. Connect to specific index
    pinecone_index = pc.Index(index_name)
    
    # 4. Wrap in LlamaIndex VectorStore
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    
    logger.info(f"Successfully connected to Serverless Pinecone DB: {index_name}")
    return vector_store

def run_ingestion():
    """
    Ingest legal documents into the Pinecone Cloud Database.
    """
    from .parser import LegalStatuteParser
    
    # 1. Parse documents
    corpus_file = os.path.join(os.path.dirname(__file__), '..', 'data', 'legal_corpus.json')
    parser = LegalStatuteParser(corpus_file)
    docs = parser.parse_to_documents()
    nodes, leaf_nodes = parser.get_hierarchical_nodes(docs)

    logger.info(f"Parsed {len(nodes)} hierarchical nodes ready for Cloud ingestion.")

    # 2. Connect to Pinecone
    try:
        vector_store = get_vector_store()
    except ValueError as e:
        logger.error(str(e))
        return None

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # 3. Upload embeddings to Cloud
    logger.info("Uploading vectors to Pinecone Cloud... This may take a moment.")
    index = VectorStoreIndex(
        nodes, 
        storage_context=storage_context,
        show_progress=True
    )
    
    logger.info("Cloud Vector DB Ingestion Complete! Data is now globally available.")
    return index

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_ingestion()
