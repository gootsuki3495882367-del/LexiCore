sed -i 's/--- \[SYSTEM INSTRUCTIONS\] ---/--- \[SYSTEM INSTRUCTIONS\] ---/g' backend/rag/engine.py
sed -i 's/--- \[SYSTEM INSTRUCTIONS (FALLBACK)\] ---/--- \[SYSTEM INSTRUCTIONS\] ---/g' backend/rag/engine.py
