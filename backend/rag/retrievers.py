import os
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.postprocessor import LLMRerank
from llama_index.core import VectorStoreIndex
from llama_index.llms.openai import OpenAI
from llama_index.core import Settings

Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.0)

def build_retriever(index: VectorStoreIndex):
    vector_retriever = index.as_retriever(similarity_top_k=20)
    
    bm25_persist_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'bm25')
    try:
        bm25_retriever = BM25Retriever.from_persist_dir(bm25_persist_dir)
        bm25_retriever.similarity_top_k = 20
    except Exception as e:
        print(f"BM25 loads failed from {bm25_persist_dir}. Fallback to index nodes.")
        nodes = list(index.docstore.docs.values()) if index.docstore else []
        bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=20)
    
    fusion_retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        num_queries=1,
        mode="relative_score",
        retriever_weights=[0.7, 0.3],
        similarity_top_k=20,
        use_async=True,
    )
    
    return fusion_retriever

def build_postprocessors():
    # LLMRerank is used to ensure semantic logic deduction with top_n=2 for latency optimization
    return [LLMRerank(top_n=2, llm=Settings.llm)]
