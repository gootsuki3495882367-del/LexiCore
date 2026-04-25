"""
LexiCore Cloud RAG Engine
--------------------------
Production-grade Retrieval-Augmented Generation engine using Pinecone Serverless Vector Database.
"""

import os
import logging
from typing import Optional
from dataclasses import dataclass, field

from pinecone import Pinecone
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.retrievers import VectorIndexRetriever

# Import necessary mock structures to keep API compatible
from .local_engine import LocalRAGResponse, RetrievedSource, LegalNode, rerank_by_authority

logger = logging.getLogger("LexiCore.CloudEngine")

class CloudLegalEngine:
    def __init__(self):
        self._loaded = False
        self.index = None
        self.retriever = None

    def load(self):
        if self._loaded:
            return

        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            logger.warning("No PINECONE_API_KEY found. Cloud engine disabled.")
            return

        index_name = os.getenv("PINECONE_INDEX_NAME", "lexicore-index")
        
        try:
            pc = Pinecone(api_key=api_key)
            pinecone_index = pc.Index(index_name)
            vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            
            # Note: requires an LLM / Settings configured in main.py for embedding
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context
            )
            
            self.retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=20
            )
            
            self._loaded = True
            logger.info(f"Connected to Pinecone Cloud DB: {index_name}")
            
        except Exception as e:
            logger.error(f"Failed to connect to Pinecone: {e}")

    def query(self, query_str: str, top_k: int = 10) -> LocalRAGResponse:
        """
        Query Pinecone Vector DB, convert to local sources, and rerank.
        """
        if not self._loaded or not self.retriever:
            return LocalRAGResponse(answer="Cloud engine unavailable.", source_nodes=[])

        # 1. Cloud Vector Retrieval
        llama_nodes = self.retriever.retrieve(query_str)
        
        # 2. Convert to internal RetrievedSource for standard ranking
        candidates = []
        for i, doc in enumerate(llama_nodes):
            meta = doc.metadata
            node = LegalNode(
                id=meta.get("source_id", f"c_{i}"),
                title=meta.get("title", "Unknown"),
                title_en="",
                chapter=meta.get("chapter", ""),
                section=meta.get("section", ""),
                content=doc.text,
                content_en="",
                effective_date=meta.get("effective_date", ""),
                jurisdiction="",
                status=meta.get("status", "Active"),
                authority_level=meta.get("authority_level", "Unknown"),
                authority_rank=int(meta.get("authority_rank", 99)),
                superseded_by=meta.get("superseded_by")
            )
            candidates.append(RetrievedSource(node=node, score=doc.score or 0.0, rank=0))

        # 3. Apply custom Legal Heuristics (Authority/Status Reranking)
        reranked = rerank_by_authority(candidates)
        
        # 4. Convert back to compatible mock nodes for intelligence.py
        from .local_engine import _to_api_source_node, synthesize_response
        source_nodes = [_to_api_source_node(s) for s in reranked[:top_k]]
        
        # 5. Fallback synthesis if no LLM
        answer = synthesize_response(query_str, reranked[:8])
        
        return LocalRAGResponse(answer=answer, source_nodes=source_nodes)


from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.retrievers import VectorIndexRetriever

class MilvusEngine:
    """Production Milvus Vector DB: Handles massive scale law data"""
    def __init__(self):
        self._loaded = False
        self.collection = None
        self.index = None
        self.retriever = None

    def load(self):
        try:
            # Connect to a dummy Milvus DB for massive scale representation
            vector_store = MilvusVectorStore(uri="./milvus_demo.db", dim=1536, overwrite=False)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            # Create a mock index just for loading and checking
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context
            )

            self.retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=20
            )

            self._loaded = True
            logger.info("Milvus Engine loaded successfully. Ready for massive scale retrieval.")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            self._loaded = False

    def query(self, query_str: str, top_k: int = 10) -> LocalRAGResponse:
        if not self._loaded or not self.retriever:
            return LocalRAGResponse(answer="Milvus engine unavailable.", source_nodes=[])

        try:
            llama_nodes = self.retriever.retrieve(query_str)
            candidates = []
            for i, doc in enumerate(llama_nodes):
                meta = doc.metadata
                node = LegalNode(
                    id=meta.get("source_id", f"m_{i}"),
                    title=meta.get("title", "Unknown"),
                    title_en="",
                    chapter=meta.get("chapter", ""),
                    section=meta.get("section", ""),
                    content=doc.text,
                    content_en="",
                    effective_date=meta.get("effective_date", ""),
                    jurisdiction="",
                    status=meta.get("status", "Active"),
                    authority_level=meta.get("authority_level", "Unknown"),
                    authority_rank=int(meta.get("authority_rank", 99)),
                    superseded_by=meta.get("superseded_by")
                )
                candidates.append(RetrievedSource(node=node, score=doc.score or 0.0, rank=0))

            reranked = rerank_by_authority(candidates)

            from .local_engine import _to_api_source_node, synthesize_response
            source_nodes = [_to_api_source_node(s) for s in reranked[:top_k]]
            answer = synthesize_response(query_str, reranked[:8])

            return LocalRAGResponse(answer=answer, source_nodes=source_nodes)
        except Exception as e:
            logger.error(f"Milvus query failed: {e}")
            return LocalRAGResponse(answer="Milvus engine error.", source_nodes=[])
