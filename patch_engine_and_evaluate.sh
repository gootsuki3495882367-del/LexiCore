#!/bin/bash

# Ensure we're in the project root
cd "$(dirname "$0")"

# Evaluate RAG
python3 backend/evaluate_rag.py

# Parse faithfulness from the evaluation results
FAITHFULNESS=$(python3 -c "import json; f=open('backend/data/eval_results.json'); data=json.load(f); print(data['summary'].get('faithfulness', 0))")

echo "Faithfulness score: $FAITHFULNESS"

# Check if faithfulness is below 0.9
if awk "BEGIN {exit !($FAITHFULNESS < 0.9)}"; then
    echo "Warning: Faithfulness score is below 0.9. Rolling back LEXICORE_SYSTEM_PROMPT_VERSION."
    if [ -f .env ]; then
        sed -i 's/^LEXICORE_SYSTEM_PROMPT_VERSION=.*/LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1/' .env
    else
        echo "LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1" > .env
    fi
else
    echo "Faithfulness score is acceptable."
fi
