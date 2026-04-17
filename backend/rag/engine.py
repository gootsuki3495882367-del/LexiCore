from llama_index.core.query_engine import CitationQueryEngine
from llama_index.core import VectorStoreIndex
from .retrievers import build_retriever, build_postprocessors
from ..utils.logger import log_source_usage

def get_engine(index: VectorStoreIndex):
    
    fusion_retriever = build_retriever(index)
    postprocessors = build_postprocessors()
    
    # We use CitationQueryEngine to enforce zero hallucination by providing tags
    # We set huge citation_chunk_size and 0 overlap so we don't break existing Article Nodes
    engine = CitationQueryEngine.from_args(
        index,
        retriever=fusion_retriever,
        node_postprocessors=postprocessors,
        citation_chunk_size=10240,
        citation_chunk_overlap=0,
    )
    
    return engine

import os

def query_lexicore(engine, query_str: str):
    # LexiCore Enhanced Prompt Injection: 
    # Ensures LLM acts on Temporal and Hierarchy metadata injected into textual chunks.

    # Use environment variable to determine if we are in fallback mode
    prompt_version = os.environ.get("LEXICORE_SYSTEM_PROMPT_VERSION", "stable")

    if prompt_version == "fallback_v1":
        system_instructions = (
            "--- [SYSTEM INSTRUCTIONS (FALLBACK)] ---\n"
            "1. Temporal Awareness: If any retrieved statute text states '**Status**: Expired' or similar, you MUST generate a high-visibility warning. Prioritize Active laws.\n"
            "2. Hierarchy of Authority: Constitution > Law > Admin Regulation > Local Regulation.\n"
            "3. Always use the citation format [1], [2] as strictly requested."
        )
    else:
        system_instructions = (
            "--- [SYSTEM INSTRUCTIONS] ---\n"
            "1. Temporal Awareness: If any retrieved statute text states '**Status**: Expired' or similar, you MUST generate a high-visibility warning (e.g., 'Warning: This statute is expired/revised.'). Prioritize Active laws.\n"
            "2. Hierarchy of Authority: If laws conflict, prioritize them by Authority Level: Constitution > Law > Admin Regulation > Local Regulation. Explain your hierarchy reasoning if a conflict exists.\n"
            "3. Always use the citation format [1], [2] as strictly requested."
        )

    enhanced_query = f"{query_str}\n\n{system_instructions}"
    response = engine.query(enhanced_query)
    
    # Observability layer
    for source_node in response.source_nodes:
        node = source_node.node
        source_id = node.metadata.get("source_id", "UNKNOWN ID")
        log_source_usage(query_str, source_id, node.get_content())
        
    return response
