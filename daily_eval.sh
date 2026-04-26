#!/bin/bash

# Run RAG evaluation
python3 backend/evaluate_rag.py

# Check the results
EVAL_RESULTS="backend/data/eval_results.json"
if [ -f "$EVAL_RESULTS" ]; then
    PRECISION=$(grep -oP '"avg_precision": \K[0-9.]+' "$EVAL_RESULTS")

    # Check if precision is below 0.9 using python (since bash can't easily compare floats)
    IS_BELOW=$(python3 -c "print(1 if $PRECISION < 0.9 else 0)")

    if [ "$IS_BELOW" -eq 1 ]; then
        echo "WARNING: Faithfulness/Precision ($PRECISION) fell below 0.9!"
        echo "Rolling back system prompt version to fallback_v1..."
        export LEXICORE_SYSTEM_PROMPT_VERSION="fallback_v1"
    else
        echo "Evaluation passed. Precision is $PRECISION."
    fi
else
    echo "Evaluation results not found."
fi
