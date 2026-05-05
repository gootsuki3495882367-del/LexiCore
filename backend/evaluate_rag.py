"""
LexiCore RAG Evaluation Suite (Offline)
-----------------------------------------
Automated evaluation of the local RAG engine against a curated benchmark
of 20 legal questions. Measures retrieval precision, recall, and response quality
without requiring any external LLM API.

Usage:
    python -m backend.evaluate_rag
"""

import json
import os
import sys
import time
import logging
from dataclasses import dataclass

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger("LexiCore.Eval")


@dataclass
class EvalResult:
    """Result of a single evaluation question."""
    question_id: str
    question: str
    precision: float  # How many retrieved sources are in expected sources
    recall: float     # How many expected sources were retrieved
    response_length: int
    latency_ms: float
    retrieved_ids: list
    expected_ids: list
    answer_snippet: str


def run_evaluation():
    """Execute the full evaluation suite."""
    from backend.rag.local_engine import LocalLegalEngine

    # Load evaluation dataset
    eval_path = os.path.join(os.path.dirname(__file__), 'data', 'eval_dataset.json')
    with open(eval_path, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    # Initialize engine
    engine = LocalLegalEngine()
    engine.load()
    logger.info(f"Engine loaded with {len(engine.nodes)} statutes")

    results = []
    total_precision = 0.0
    total_recall = 0.0

    print("\n" + "=" * 70)
    print("  LexiCore RAG Evaluation Suite")
    print("=" * 70)

    for item in eval_data:
        qid = item["id"]
        question = item["question"]
        expected_sources = item["expected_sources"]

        # Execute query
        start = time.time()
        response = engine.query(question, top_k=8)
        latency = (time.time() - start) * 1000

        # Extract retrieved source IDs
        retrieved_ids = []
        for sn in response.source_nodes:
            sid = sn.node.metadata.get("source_id", "")
            if sid:
                retrieved_ids.append(sid)

        # Calculate metrics
        retrieved_set = set(retrieved_ids)
        expected_set = set(expected_sources)

        # Precision: what fraction of retrieved sources are relevant?
        true_positive = len(retrieved_set & expected_set)
        precision = true_positive / len(retrieved_set) if retrieved_set else 0.0

        # Recall: what fraction of expected sources were retrieved?
        recall = true_positive / len(expected_set) if expected_set else 0.0

        total_precision += precision
        total_recall += recall

        answer_snippet = str(response)[:150]

        result = EvalResult(
            question_id=qid,
            question=question,
            precision=round(precision, 3),
            recall=round(recall, 3),
            response_length=len(str(response)),
            latency_ms=round(latency, 1),
            retrieved_ids=retrieved_ids,
            expected_ids=expected_sources,
            answer_snippet=answer_snippet
        )
        results.append(result)

        # Display result
        recall_marker = "[OK]" if recall >= 1.0 else "[~~]" if recall > 0 else "[XX]"
        print(f"\n{recall_marker} [{qid}] {question}")
        print(f"   Precision: {precision:.1%} | Recall: {recall:.1%} | Latency: {latency:.0f}ms")
        print(f"   Expected:  {expected_sources}")
        print(f"   Retrieved: {retrieved_ids[:5]}")

    # Summary
    n = len(results)
    avg_precision = total_precision / n if n > 0 else 0
    avg_recall = total_recall / n if n > 0 else 0
    avg_latency = sum(r.latency_ms for r in results) / n if n > 0 else 0
    perfect_recall = sum(1 for r in results if r.recall >= 1.0)
    # Use precision as a proxy for faithfulness
    faithfulness = avg_precision

    print("\n" + "=" * 70)
    print("  EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Questions:        {n}")
    print(f"  Avg Precision:    {avg_precision:.1%}")
    print(f"  Avg Recall:       {avg_recall:.1%}")
    print(f"  Faithfulness:     {faithfulness:.1%}")
    print(f"  Perfect Recall:   {perfect_recall}/{n} ({perfect_recall/n:.0%})")
    print(f"  Avg Latency:      {avg_latency:.1f}ms")
    print("=" * 70)

    # Export results
    output = {
        "summary": {
            "total_questions": n,
            "avg_precision": round(avg_precision, 4),
            "avg_recall": round(avg_recall, 4),
            "faithfulness": round(faithfulness, 4),
            "perfect_recall_count": perfect_recall,
            "avg_latency_ms": round(avg_latency, 2)
        },
        "results": [
            {
                "id": r.question_id,
                "question": r.question,
                "precision": r.precision,
                "recall": r.recall,
                "latency_ms": r.latency_ms,
                "retrieved_ids": r.retrieved_ids,
                "expected_ids": r.expected_ids,
            }
            for r in results
        ]
    }

    output_path = os.path.join(os.path.dirname(__file__), 'data', 'eval_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  Results exported to: {output_path}")

    # Return summary for programmatic use
    return output["summary"]


if __name__ == "__main__":
    run_evaluation()
