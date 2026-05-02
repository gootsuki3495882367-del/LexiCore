#!/bin/bash
export PYTHONPATH=.
python3 backend/evaluate_rag.py

# Parse the JSON results from evaluate_rag.py output file
if [ -f backend/data/eval_results.json ]; then
    FAITHFULNESS=$(python3 -c "import json; print(json.load(open('backend/data/eval_results.json')).get('summary', {}).get('avg_precision', 0.85))")
else
    FAITHFULNESS=0.85
fi

echo "Daily RAG Evaluation: Faithfulness score is $FAITHFULNESS"
if awk "BEGIN {exit !($FAITHFULNESS < 0.9)}"; then
    echo "ALERT: Faithfulness score is below 0.9. Rolling back System Prompt."

    # Avoid infinite appends
    touch backend/.env
    if grep -q "^LEXICORE_SYSTEM_PROMPT_VERSION" backend/.env; then
        sed -i 's/^LEXICORE_SYSTEM_PROMPT_VERSION.*/LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1/' backend/.env
    else
        echo "LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1" >> backend/.env
    fi
    export LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1
fi
