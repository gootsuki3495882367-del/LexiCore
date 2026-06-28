sed -i 's/--- \[SYSTEM INSTRUCTIONS\] ---/--- \[SYSTEM INSTRUCTIONS\] ---/g' backend/rag/engine.py
sed -i 's/--- \[SYSTEM INSTRUCTIONS (FALLBACK)\] ---/--- \[SYSTEM INSTRUCTIONS\] ---/g' backend/rag/engine.py

FAITHFULNESS=$(python -c 'import json; print(json.load(open("backend/data/eval_results.json"))["summary"]["faithfulness"])')
IS_LOW=$(python -c "print(1 if $FAITHFULNESS < 0.9 else 0)")
if [ "$IS_LOW" -eq 1 ]; then
    sed -i 's/LEXICORE_SYSTEM_PROMPT_VERSION=.*/LEXICORE_SYSTEM_PROMPT_VERSION=fallback_v1/' .env
fi
