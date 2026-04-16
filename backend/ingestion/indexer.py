import os
import sqlalchemy
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.retrievers.bm25 import BM25Retriever
from .parser import LegalStatuteParser

def get_vector_store():
    DATABASE_URL = os.getenv("POSTGRES_URL", "postgresql://user:password@localhost:5432/lexicore")
    url = sqlalchemy.make_url(DATABASE_URL)
    
    vector_store = PGVectorStore.from_params(
        database=url.database,
        host=url.host,
        password=url.password,
        port=url.port,
        user=url.username,
        table_name="legal_embeddings",
        embed_dim=1536
    )
    return vector_store

def run_ingestion():
    parser = LegalStatuteParser(os.path.join(os.path.dirname(__file__), '..', 'mock_statutes.json'))
    docs = parser.parse_to_documents()
    nodes, leaf_nodes = parser.get_hierarchical_nodes(docs)

    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    index = VectorStoreIndex(
        nodes, 
        storage_context=storage_context,
        show_progress=True
    )

    # Persist BM25 Index
    bm25_persist_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'bm25')
    os.makedirs(bm25_persist_dir, exist_ok=True)
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=20)
    bm25_retriever.persist(bm25_persist_dir)
    print(f"BM25 Index persisted to {bm25_persist_dir}")
    
    return index

if __name__ == "__main__":
    run_ingestion()
