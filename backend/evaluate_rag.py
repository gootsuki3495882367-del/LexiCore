import os
from dotenv import load_dotenv

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision
)
from rag.engine import get_engine
from ingestion.indexer import get_vector_store
from llama_index.core import VectorStoreIndex

load_dotenv()

# Example Evaluation Dataset
EVAL_QUESTIONS = [
    "如果口头合同金额巨大，是否有效？",
    "什么情况下合同会被判定无效？"
]
EVAL_GROUND_TRUTHS = [
    ["根据第10条规定，大于10,000美元的高价值资产转移，口头合同是不被认可的，必须采用书面形式。"],
    ["根据第52条，如果存在欺诈胁迫、恶意串通损害他人利益、以合法形式掩盖非法目的，或者违反强制性规定，合同无效。"]
]

def conduct_evaluation():
    print("Initializing LexiCore RAG for Evaluation...")
    vector_store = get_vector_store()
    index = VectorStoreIndex.from_vector_store(vector_store)
    engine = get_engine(index)
    
    data_samples = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }
    
    for i, question in enumerate(EVAL_QUESTIONS):
        print(f"Evaluating Question: {question}")
        response = engine.query(question)
        
        # Extract RAG Output
        contexts = [node.node.get_content() for node in response.source_nodes]
        answer = str(response)
        
        data_samples["question"].append(question)
        data_samples["answer"].append(answer)
        data_samples["contexts"].append(contexts)
        data_samples["ground_truth"].append(EVAL_GROUND_TRUTHS[i][0]) # Ground truth usually is list of strings or string
        
    # Build HuggingFace Dataset
    dataset = Dataset.from_dict(data_samples)
    
    print("\nRunning Ragas Evaluation Metrics: Faithfulness, Answer Relevance, Context Precision")
    results = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision
        ]
    )
    
    print("\n========== EVALUATION RESULTS ==========")
    print(results)
    
    # Save results directly
    df = results.to_pandas()
    df.to_csv("rag_evaluation_metrics.csv", index=False)
    print("\nMetrics exported to rag_evaluation_metrics.csv")

if __name__ == "__main__":
    if "OPENAI_API_KEY" not in os.environ:
        print("OPENAI_API_KEY is required for RAGAS evaluation.")
    else:
        conduct_evaluation()
