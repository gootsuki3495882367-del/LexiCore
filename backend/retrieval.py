import os
import logging
from dotenv import load_dotenv

from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.postprocessor.cohere_rerank import CohereRerank  # or LLMRerank
from llama_index.core.postprocessor import LLMRerank
from llama_index.llms.openai import OpenAI
from sqlalchemy import make_url
from llama_index.core import Settings

load_dotenv()

PG_URL = os.getenv("POSTGRES_URL", "postgresql://user:password@localhost:5432/lexicore")
BM25_PERSIST_DIR = "./data/bm25"

def setup_query_engine():
    # Setup global LLM for synthesis and reranking
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1)

    url = make_url(PG_URL)
    
    # Needs to handle the scenario where tables are not yet created or vector store is empty,
    # but assuming ingestion happens first.
    vector_store = PGVectorStore.from_params(
        database=url.database,
        host=url.host,
        password=url.password,
        port=url.port,
        user=url.username,
        table_name="lexicore_statutes",
        embed_dim=1536
    )

    index = VectorStoreIndex.from_vector_store(vector_store)
    vector_retriever = index.as_retriever(similarity_top_k=20)

    try:
        bm25_retriever = BM25Retriever.from_persist_dir(BM25_PERSIST_DIR)
        bm25_retriever.similarity_top_k = 20
        logging.info("Successfully loaded BM25 from persist directory.")
    except Exception as e:
        logging.warning("Could not load BM25, maybe not ingested yet. Falling back to empty retriever.")
        bm25_retriever = None

    retrievers = [vector_retriever]
    if bm25_retriever:
        retrievers.append(bm25_retriever)

    fusion_retriever = QueryFusionRetriever(
        retrievers=retrievers,
        similarity_top_k=20,
        num_queries=1,  # Single query, just RRF fusion
        mode="reciprocal_rerank",
        use_async=True
    )

    reranker = LLMRerank(
        top_n=5,
        llm=Settings.llm,
    )

    query_engine = index.as_query_engine(
        similarity_top_k=20,
        node_postprocessors=[reranker],
        retriever=fusion_retriever
    )

    return query_engine
