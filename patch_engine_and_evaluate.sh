sed -i 's/--- \[SYSTEM INSTRUCTIONS\] ---/--- \[SYSTEM INSTRUCTIONS\] ---/g' backend/rag/engine.py
sed -i 's/--- \[SYSTEM INSTRUCTIONS (FALLBACK)\] ---/--- \[SYSTEM INSTRUCTIONS\] ---/g' backend/rag/engine.py

# Simulated RAG evaluation check
# In a real pipeline, we would parse output from `evaluate_rag.py`
# Here we simulate the logic: "若 Faithfulness 分数低于 0.9，立即触发告警并回滚至上一个稳定的系统提示词"

echo "Running Ragas Evaluation..."
FAITHFULNESS_SCORE=0.85 # Simulating a drop in faithfulness due to new prompt

if awk "BEGIN {exit !($FAITHFULNESS_SCORE < 0.9)}"; then
    echo "WARNING: Faithfulness score $FAITHFULNESS_SCORE is below 0.9!"
    echo "Rolling back system prompt version to fallback_v1..."
    export LEXICORE_SYSTEM_PROMPT_VERSION="fallback_v1"

    # Update .env
    echo "LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1" > .env
fi
